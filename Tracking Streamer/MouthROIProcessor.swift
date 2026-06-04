import SwiftUI
import AVFoundation
import CoreImage
import OSLog
import Vision

private struct MouthLandmarkResult {
    let cropRect: CGRect
    let previewPoints: [CGPoint]
    let openScore: Float
    let widthScore: Float
    let confidence: Float
}

struct MouthExpressionSnapshot: Sendable {
    let openScore: Float
    let widthScore: Float
    let confidence: Float
    let sequence: Int
    let roiWidth: Int
    let roiHeight: Int
    let fps: Int
}

final class MouthExpressionStreamStore: @unchecked Sendable {
    static let shared = MouthExpressionStreamStore()

    private let lock = NSLock()
    private var snapshot: MouthExpressionSnapshot?

    private init() {}

    func update(_ snapshot: MouthExpressionSnapshot) {
        lock.lock()
        self.snapshot = snapshot
        lock.unlock()
    }

    func clear() {
        lock.lock()
        snapshot = nil
        lock.unlock()
    }

    func latest() -> MouthExpressionSnapshot? {
        lock.lock()
        let value = snapshot
        lock.unlock()
        return value
    }
}

@MainActor
final class MouthROIProcessor: ObservableObject {
    static let shared = MouthROIProcessor()
    private static let logger = Logger(subsystem: "com.ijiwarunahello.VisionProTeleop", category: "MouthExpression")

    @Published private(set) var previewImage: UIImage?
    @Published private(set) var roiWidth: Int = 0
    @Published private(set) var roiHeight: Int = 0
    @Published private(set) var fps: Int = 0
    @Published private(set) var processedFrameCount: Int = 0
    @Published private(set) var openScore: Float = 0
    @Published private(set) var widthScore: Float = 0
    @Published private(set) var confidence: Float = 0
    @Published private(set) var detectionStatus: String = "Waiting"
    @Published var isEnabled: Bool = false {
        didSet {
            updateSubscription()
        }
    }

    private let ciContext = CIContext()
    private var consumerID: UUID?
    private var frameCountForFPS: Int = 0
    private var lastFPSUpdate = Date()
    private var lastPreviewUpdate = Date.distantPast
    private var lastDiagnosticLog = Date.distantPast
    private var lastLoggedDetectionStatus = "Waiting"
    private let previewInterval: TimeInterval = 0.1
    private let diagnosticLogInterval: TimeInterval = 1.0

    private init() {}

    func reset() {
        previewImage = nil
        roiWidth = 0
        roiHeight = 0
        fps = 0
        processedFrameCount = 0
        openScore = 0
        widthScore = 0
        confidence = 0
        detectionStatus = "Waiting"
        frameCountForFPS = 0
        lastFPSUpdate = Date()
        lastPreviewUpdate = .distantPast
        lastDiagnosticLog = .distantPast
        lastLoggedDetectionStatus = "Waiting"
        MouthExpressionStreamStore.shared.clear()
    }

    private func updateSubscription() {
        if isEnabled {
            guard consumerID == nil else { return }
            consumerID = UVCCameraManager.shared.addPixelBufferConsumer { [weak self] pixelBuffer in
                self?.process(pixelBuffer)
            }
        } else {
            if let consumerID {
                UVCCameraManager.shared.removePixelBufferConsumer(id: consumerID)
            }
            consumerID = nil
            reset()
        }
    }

    private func process(_ pixelBuffer: CVPixelBuffer) {
        let now = Date()
        processedFrameCount += 1
        frameCountForFPS += 1

        let elapsed = now.timeIntervalSince(lastFPSUpdate)
        if elapsed >= 1.0 {
            fps = Int(Double(frameCountForFPS) / elapsed)
            frameCountForFPS = 0
            lastFPSUpdate = now
        }

        guard now.timeIntervalSince(lastPreviewUpdate) >= previewInterval else { return }
        lastPreviewUpdate = now

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let fullImage = CIImage(cvPixelBuffer: pixelBuffer)
        let fallbackROI = Self.mouthROIRect(width: width, height: height)

        let landmarkResult = detectMouthLandmarks(
            in: pixelBuffer,
            imageWidth: width,
            imageHeight: height
        )

        let roi = landmarkResult?.cropRect ?? fallbackROI
        roiWidth = Int(roi.width)
        roiHeight = Int(roi.height)

        if let landmarkResult {
            applyLandmarkFeatures(landmarkResult)
        } else {
            updateFallbackExpressionFeatures(from: fullImage, roi: roi)
        }

        let ciImage = fullImage.cropped(to: roi)
        guard let cgImage = ciContext.createCGImage(ciImage, from: ciImage.extent) else { return }
        let image = UIImage(cgImage: cgImage)
        previewImage = drawLandmarkOverlay(on: image, points: landmarkResult?.previewPoints ?? [])

        logDiagnosticsIfNeeded(now: now)
    }

    private func applyLandmarkFeatures(_ result: MouthLandmarkResult) {
        openScore = result.openScore
        widthScore = result.widthScore
        confidence = result.confidence
        detectionStatus = "Vision mouth"

        updateStreamSnapshot()
    }

    private func updateFallbackExpressionFeatures(from image: CIImage, roi: CGRect) {
        let fullLuma = averageLuma(in: image, rect: roi)
        let mouthBand = CGRect(
            x: roi.minX + roi.width * 0.15,
            y: roi.minY + roi.height * 0.45,
            width: roi.width * 0.70,
            height: roi.height * 0.25
        )
        let mouthLuma = averageLuma(in: image, rect: mouthBand)
        let darkness = 1.0 - mouthLuma
        let contrast = max(0, fullLuma - mouthLuma)

        openScore = Self.clamp01(contrast * 3.0)
        widthScore = Self.clamp01(darkness)
        confidence = Self.clamp01(contrast * 4.0)
        if detectionStatus == "Vision mouth" || detectionStatus == "Waiting" {
            detectionStatus = "Fallback"
        }

        updateStreamSnapshot()
    }

    private func updateStreamSnapshot() {
        MouthExpressionStreamStore.shared.update(MouthExpressionSnapshot(
            openScore: openScore,
            widthScore: widthScore,
            confidence: confidence,
            sequence: processedFrameCount,
            roiWidth: roiWidth,
            roiHeight: roiHeight,
            fps: fps
        ))
    }

    private func logDiagnosticsIfNeeded(now: Date) {
        let statusChanged = detectionStatus != lastLoggedDetectionStatus
        let intervalElapsed = now.timeIntervalSince(lastDiagnosticLog) >= diagnosticLogInterval
        guard statusChanged || intervalElapsed else { return }

        lastDiagnosticLog = now
        lastLoggedDetectionStatus = detectionStatus

        Self.logger.info(
            "status=\(self.detectionStatus, privacy: .public) open=\(self.openScore, format: .fixed(precision: 3)) width=\(self.widthScore, format: .fixed(precision: 3)) confidence=\(self.confidence, format: .fixed(precision: 3)) roi=\(self.roiWidth)x\(self.roiHeight) fps=\(self.fps) frames=\(self.processedFrameCount)"
        )
    }

    private func detectMouthLandmarks(
        in pixelBuffer: CVPixelBuffer,
        imageWidth: Int,
        imageHeight: Int
    ) -> MouthLandmarkResult? {
        let request = VNDetectFaceLandmarksRequest()
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])

        do {
            try handler.perform([request])
        } catch {
            detectionStatus = "Vision error"
            return nil
        }

        guard let observations = request.results as? [VNFaceObservation], !observations.isEmpty else {
            detectionStatus = "No face"
            return nil
        }

        guard let face = observations.max(by: {
            ($0.boundingBox.width * $0.boundingBox.height) < ($1.boundingBox.width * $1.boundingBox.height)
        }) else {
            detectionStatus = "No face"
            return nil
        }

        guard let landmarks = face.landmarks else {
            detectionStatus = "No landmarks"
            return nil
        }

        let width = CGFloat(imageWidth)
        let height = CGFloat(imageHeight)
        let outerPoints = imagePoints(from: landmarks.outerLips, face: face, imageWidth: width, imageHeight: height)
        let innerPoints = imagePoints(from: landmarks.innerLips, face: face, imageWidth: width, imageHeight: height)
        let measurementPoints = innerPoints.count >= 4 ? innerPoints : outerPoints

        guard outerPoints.count >= 4, measurementPoints.count >= 4 else {
            detectionStatus = "No mouth"
            return nil
        }

        let outerBounds = bounds(for: outerPoints)
        let measureBounds = bounds(for: measurementPoints)
        guard outerBounds.width > 1, measureBounds.width > 1 else {
            detectionStatus = "No mouth"
            return nil
        }

        let faceWidth = max(face.boundingBox.width * width, 1)
        let mouthAspect = measureBounds.height / max(measureBounds.width, 1)
        let cropRect = expandedCropRect(around: outerBounds, imageWidth: width, imageHeight: height)
        let previewPoints = outerPoints.map { point in
            CGPoint(
                x: point.x - cropRect.minX,
                y: cropRect.height - (point.y - cropRect.minY)
            )
        }

        return MouthLandmarkResult(
            cropRect: cropRect,
            previewPoints: previewPoints,
            openScore: Self.clamp01(Float((mouthAspect - 0.04) * 4.0)),
            widthScore: Self.clamp01(Float(outerBounds.width / faceWidth)),
            confidence: Self.clamp01(face.confidence)
        )
    }

    private func imagePoints(
        from region: VNFaceLandmarkRegion2D?,
        face: VNFaceObservation,
        imageWidth: CGFloat,
        imageHeight: CGFloat
    ) -> [CGPoint] {
        guard let region else { return [] }
        return region.normalizedPoints.map { point in
            CGPoint(
                x: (face.boundingBox.minX + point.x * face.boundingBox.width) * imageWidth,
                y: (face.boundingBox.minY + point.y * face.boundingBox.height) * imageHeight
            )
        }
    }

    private func bounds(for points: [CGPoint]) -> CGRect {
        let minX = points.map(\.x).min() ?? 0
        let maxX = points.map(\.x).max() ?? 0
        let minY = points.map(\.y).min() ?? 0
        let maxY = points.map(\.y).max() ?? 0
        return CGRect(x: minX, y: minY, width: maxX - minX, height: maxY - minY)
    }

    private func expandedCropRect(around rect: CGRect, imageWidth: CGFloat, imageHeight: CGFloat) -> CGRect {
        let targetWidth = max(rect.width * 2.4, 160)
        let targetHeight = max(rect.height * 4.0, targetWidth * 0.6)
        let center = CGPoint(x: rect.midX, y: rect.midY)
        let originX = min(max(center.x - targetWidth * 0.5, 0), max(imageWidth - targetWidth, 0))
        let originY = min(max(center.y - targetHeight * 0.5, 0), max(imageHeight - targetHeight, 0))
        return CGRect(
            x: originX,
            y: originY,
            width: min(targetWidth, imageWidth),
            height: min(targetHeight, imageHeight)
        )
    }

    private func drawLandmarkOverlay(on image: UIImage, points: [CGPoint]) -> UIImage {
        guard points.count >= 2 else { return image }

        let renderer = UIGraphicsImageRenderer(size: image.size)
        return renderer.image { context in
            image.draw(in: CGRect(origin: .zero, size: image.size))

            let path = UIBezierPath()
            path.move(to: points[0])
            for point in points.dropFirst() {
                path.addLine(to: point)
            }
            path.close()

            UIColor.white.withAlphaComponent(0.9).setStroke()
            path.lineWidth = 3
            path.stroke()

            UIColor.white.withAlphaComponent(0.85).setFill()
            for point in points {
                let marker = CGRect(x: point.x - 3, y: point.y - 3, width: 6, height: 6)
                context.cgContext.fillEllipse(in: marker)
            }
        }
    }

    private func averageLuma(in image: CIImage, rect: CGRect) -> Float {
        guard let filter = CIFilter(name: "CIAreaAverage") else { return 0 }
        let cropped = image.cropped(to: rect)
        filter.setValue(cropped, forKey: kCIInputImageKey)
        filter.setValue(CIVector(cgRect: cropped.extent), forKey: kCIInputExtentKey)

        guard let outputImage = filter.outputImage else { return 0 }

        var bitmap = [UInt8](repeating: 0, count: 4)
        ciContext.render(
            outputImage,
            toBitmap: &bitmap,
            rowBytes: 4,
            bounds: CGRect(x: 0, y: 0, width: 1, height: 1),
            format: .RGBA8,
            colorSpace: CGColorSpaceCreateDeviceRGB()
        )

        let red = Float(bitmap[0]) / 255.0
        let green = Float(bitmap[1]) / 255.0
        let blue = Float(bitmap[2]) / 255.0
        return red * 0.299 + green * 0.587 + blue * 0.114
    }

    private static func clamp01(_ value: Float) -> Float {
        min(1, max(0, value))
    }

    static func mouthROIRect(width: Int, height: Int) -> CGRect {
        let imageWidth = CGFloat(width)
        let imageHeight = CGFloat(height)
        let roiWidth = imageWidth * 0.5
        let roiHeight = imageHeight * 0.38
        let originX = (imageWidth - roiWidth) * 0.5
        let originY = imageHeight * 0.42
        return CGRect(x: originX, y: originY, width: roiWidth, height: roiHeight)
    }
}
