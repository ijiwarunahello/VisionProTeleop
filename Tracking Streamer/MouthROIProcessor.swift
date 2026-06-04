import SwiftUI
import AVFoundation
import CoreImage
import OSLog
import Vision

private struct MouthLandmarkResult {
    let outerPoints: [CGPoint]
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

    @Published private(set) var roiWidth: Int = 0
    @Published private(set) var roiHeight: Int = 0
    @Published private(set) var fps: Int = 0
    @Published private(set) var processedFrameCount: Int = 0
    @Published private(set) var openScore: Float = 0
    @Published private(set) var widthScore: Float = 0
    @Published private(set) var confidence: Float = 0
    @Published private(set) var detectionStatus: String = "Waiting"
    @Published private(set) var latestOuterPoints: [CGPoint] = []
    @Published private(set) var latestImageSize: CGSize = .zero
    @Published var isEnabled: Bool = false {
        didSet {
            updateSubscription()
        }
    }

    private let ciContext = CIContext()
    private var consumerID: UUID?
    private var frameCountForFPS: Int = 0
    private var lastFPSUpdate = Date()
    private var lastDetectionUpdate = Date.distantPast
    private var lastDiagnosticLog = Date.distantPast
    private var lastLoggedDetectionStatus = "Waiting"
    private let detectionInterval: TimeInterval = 0.1
    private let diagnosticLogInterval: TimeInterval = 1.0

    private init() {}

    func reset() {
        roiWidth = 0
        roiHeight = 0
        fps = 0
        processedFrameCount = 0
        openScore = 0
        widthScore = 0
        confidence = 0
        detectionStatus = "Waiting"
        latestOuterPoints = []
        latestImageSize = .zero
        frameCountForFPS = 0
        lastFPSUpdate = Date()
        lastDetectionUpdate = .distantPast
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

        guard now.timeIntervalSince(lastDetectionUpdate) >= detectionInterval else { return }
        lastDetectionUpdate = now

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let fullImage = CIImage(cvPixelBuffer: pixelBuffer)
        let fallbackROI = Self.mouthROIRect(width: width, height: height)

        let landmarkResult = detectMouthLandmarks(
            in: pixelBuffer,
            imageWidth: width,
            imageHeight: height
        )

        roiWidth = Int(fallbackROI.width)
        roiHeight = Int(fallbackROI.height)
        latestImageSize = CGSize(width: width, height: height)
        latestOuterPoints = landmarkResult?.outerPoints ?? []

        if let landmarkResult {
            applyLandmarkFeatures(landmarkResult)
        } else {
            updateFallbackExpressionFeatures(from: fullImage, roi: fallbackROI)
        }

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

        return MouthLandmarkResult(
            outerPoints: outerPoints,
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

    func renderOverlay(on image: UIImage) -> UIImage {
        let displaySize = image.size
        guard displaySize.width > 0, displaySize.height > 0 else { return image }

        let sourceSize = latestImageSize == .zero ? displaySize : latestImageSize
        let scaleX = displaySize.width / sourceSize.width
        let scaleY = displaySize.height / sourceSize.height

        let mappedPoints: [CGPoint] = latestOuterPoints.map { point in
            CGPoint(
                x: point.x * scaleX,
                y: displaySize.height - point.y * scaleY
            )
        }

        let renderer = UIGraphicsImageRenderer(size: displaySize)
        return renderer.image { context in
            image.draw(in: CGRect(origin: .zero, size: displaySize))

            drawLandmarks(in: context.cgContext, points: mappedPoints, displaySize: displaySize)
            drawStatsPanel(in: context.cgContext, displaySize: displaySize)
        }
    }

    private func drawLandmarks(in cg: CGContext, points: [CGPoint], displaySize: CGSize) {
        guard points.count >= 2 else { return }

        let pointSize = max(6.0, displaySize.height * 0.006)
        let lineWidth = max(2.5, displaySize.height * 0.003)

        let path = UIBezierPath()
        path.move(to: points[0])
        for point in points.dropFirst() {
            path.addLine(to: point)
        }
        path.close()

        UIColor.white.withAlphaComponent(0.9).setStroke()
        path.lineWidth = lineWidth
        path.stroke()

        UIColor.white.withAlphaComponent(0.85).setFill()
        for point in points {
            let marker = CGRect(
                x: point.x - pointSize * 0.5,
                y: point.y - pointSize * 0.5,
                width: pointSize,
                height: pointSize
            )
            cg.fillEllipse(in: marker)
        }
    }

    private func drawStatsPanel(in cg: CGContext, displaySize: CGSize) {
        let padding = max(16.0, displaySize.width * 0.012)
        let fontSize = max(22.0, displaySize.height * 0.026)
        let lineHeight = fontSize * 1.35
        let panelWidth = max(360.0, min(displaySize.width * 0.42, displaySize.width - padding * 2))
        let labelColumn = panelWidth * 0.22
        let valueColumn = panelWidth * 0.18
        let barColumn = panelWidth - labelColumn - valueColumn - padding * 2
        let lineCount = 6
        let panelHeight = padding * 2 + lineHeight * CGFloat(lineCount)
        let panel = CGRect(x: padding, y: padding, width: panelWidth, height: panelHeight)

        UIColor.black.withAlphaComponent(0.55).setFill()
        UIBezierPath(roundedRect: panel, cornerRadius: padding * 0.6).fill()

        let textAttrs: [NSAttributedString.Key: Any] = [
            .font: UIFont.monospacedSystemFont(ofSize: fontSize, weight: .medium),
            .foregroundColor: UIColor.white.withAlphaComponent(0.95),
        ]
        let labelAttrs: [NSAttributedString.Key: Any] = [
            .font: UIFont.monospacedSystemFont(ofSize: fontSize, weight: .regular),
            .foregroundColor: UIColor.white.withAlphaComponent(0.7),
        ]

        var y = panel.minY + padding
        let textX = panel.minX + padding

        let headerString = "Mouth ROI"
        headerString.draw(at: CGPoint(x: textX, y: y), withAttributes: textAttrs)
        let fpsString = "fps \(fps)"
        let fpsSize = fpsString.size(withAttributes: labelAttrs)
        fpsString.draw(
            at: CGPoint(x: panel.maxX - padding - fpsSize.width, y: y),
            withAttributes: labelAttrs
        )
        y += lineHeight

        "status: \(detectionStatus)".draw(at: CGPoint(x: textX, y: y), withAttributes: labelAttrs)
        y += lineHeight

        "frames \(processedFrameCount)   roi \(roiWidth)x\(roiHeight)"
            .draw(at: CGPoint(x: textX, y: y), withAttributes: labelAttrs)
        y += lineHeight

        let metrics: [(String, Float)] = [
            ("open", openScore),
            ("width", widthScore),
            ("conf", confidence),
        ]

        for (label, value) in metrics {
            label.draw(at: CGPoint(x: textX, y: y), withAttributes: labelAttrs)

            let valueText = String(format: "%.2f", value)
            valueText.draw(
                at: CGPoint(x: textX + labelColumn, y: y),
                withAttributes: textAttrs
            )

            let barOrigin = CGPoint(x: textX + labelColumn + valueColumn, y: y + fontSize * 0.28)
            let barRect = CGRect(x: barOrigin.x, y: barOrigin.y, width: barColumn, height: fontSize * 0.55)
            UIColor.white.withAlphaComponent(0.18).setFill()
            UIBezierPath(roundedRect: barRect, cornerRadius: barRect.height * 0.3).fill()

            let clamped = CGFloat(max(0, min(1, value)))
            let fillRect = CGRect(
                x: barRect.minX,
                y: barRect.minY,
                width: barRect.width * clamped,
                height: barRect.height
            )
            UIColor.white.withAlphaComponent(0.85).setFill()
            UIBezierPath(roundedRect: fillRect, cornerRadius: fillRect.height * 0.3).fill()

            y += lineHeight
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
