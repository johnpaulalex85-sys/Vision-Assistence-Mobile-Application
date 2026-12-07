package com.visionassistant.app.detection

import com.visionassistant.app.DangerLevel
import com.visionassistant.app.Detection
import com.visionassistant.app.Detector

/**
 * Stair direction parsed from a YOLO-World prompt label.
 */
enum class StairDirection { UP, DOWN, UNKNOWN }

/**
 * Normalized 0..1 stair detection produced by the independent YOLO-World stair detector.
 */
data class StairDetectionResult(
    val label: String,
    val rawPrompt: String,
    val direction: StairDirection,
    val score: Float,
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val danger: DangerLevel = DangerLevel.NONE
) {
    fun toDetection(): Detection = Detection(
        label = label,
        score = score,
        x1 = x1,
        y1 = y1,
        x2 = x2,
        y2 = y2,
        danger = danger
    )
}

/**
 * Parameters describing how an upright camera frame was letterboxed into a square model input.
 */
data class LetterboxTransform(
    val inputSize: Int,
    val scale: Float,
    val padX: Float,
    val padY: Float
) {
    companion object {
        fun compute(frameWidth: Int, frameHeight: Int, inputSize: Int): LetterboxTransform {
            val w = frameWidth.coerceAtLeast(1).toFloat()
            val h = frameHeight.coerceAtLeast(1).toFloat()
            val scale = minOf(inputSize / w, inputSize / h)
            val newW = w * scale
            val newH = h * scale
            val padX = (inputSize - newW) * 0.5f
            val padY = (inputSize - newH) * 0.5f
            return LetterboxTransform(inputSize = inputSize, scale = scale, padX = padX, padY = padY)
        }
    }
}

/**
 * Pure-Kotlin tensor parsing, label normalization, and letterbox unpadding helpers
 * for YOLO-World ONNX detection outputs.
 */
object StairOutputParser {

    fun normalizePromptLabel(rawPrompt: String): Pair<String, StairDirection> {
        val norm = rawPrompt.trim().lowercase()
        return when {
            norm == "stairs_down" || ("down" in norm && ("stair" in norm || "step" in norm)) ->
                "stairs_down" to StairDirection.DOWN
            norm == "stairs_up" || ("up" in norm && ("stair" in norm || "step" in norm)) ->
                "stairs_up" to StairDirection.UP
            else -> "stairs" to StairDirection.UNKNOWN
        }
    }

    /**
     * Parses a YOLO/YOLO-World output tensor shaped `[4 + C, N]` (channelsFirst = true)
     * or `[N, 4 + C]` (channelsFirst = false) into normalized upright-frame [StairDetectionResult]s.
     */
    fun parse(
        flatOutput: FloatArray,
        dim1: Int,
        dim2: Int,
        prompts: List<String>,
        confThreshold: Float,
        iouThreshold: Float,
        transform: LetterboxTransform,
        frameWidth: Int,
        frameHeight: Int
    ): List<StairDetectionResult> {
        if (dim1 <= 0 || dim2 <= 0 || prompts.isEmpty()) return emptyList()

        val expectedChannels = prompts.size + 4
        val channelsFirst = when {
            dim1 == expectedChannels && dim2 != expectedChannels -> true
            dim2 == expectedChannels && dim1 != expectedChannels -> false
            else -> dim1 < dim2
        }
        val numChannels = if (channelsFirst) dim1 else dim2
        val numBoxes = if (channelsFirst) dim2 else dim1
        val numClasses = numChannels - 4
        if (numClasses <= 0 || flatOutput.size < dim1 * dim2) return emptyList()

        fun valueAt(c: Int, i: Int): Float =
            if (channelsFirst) flatOutput[c * dim2 + i] else flatOutput[i * dim2 + c]

        data class RawBox(
            val cls: Int,
            val score: Float,
            val cx: Float,
            val cy: Float,
            val w: Float,
            val h: Float
        )

        val raws = ArrayList<RawBox>()
        var maxCoord = 0f
        for (i in 0 until numBoxes) {
            var bestCls = 0
            var bestScore = 0f
            for (c in 0 until numClasses) {
                val sc = valueAt(4 + c, i)
                if (sc > bestScore) {
                    bestScore = sc
                    bestCls = c
                }
            }
            if (bestScore < confThreshold) continue
            val cx = valueAt(0, i)
            val cy = valueAt(1, i)
            val w = valueAt(2, i)
            val h = valueAt(3, i)
            if (w <= 0f || h <= 0f) continue
            maxCoord = maxOf(maxCoord, cx, cy, w, h)
            raws.add(RawBox(bestCls, bestScore, cx, cy, w, h))
        }
        if (raws.isEmpty()) return emptyList()

        // Handle both pixel coordinates (0..inputSize) and normalized coordinates (0..1).
        val coordToInputPx = if (maxCoord <= 1.5f) transform.inputSize.toFloat() else 1f
        val invFrameW = 1f / frameWidth.coerceAtLeast(1).toFloat()
        val invFrameH = 1f / frameHeight.coerceAtLeast(1).toFloat()
        val invScale = 1f / transform.scale.coerceAtLeast(1e-6f)

        val mapped = raws.mapNotNull { r ->
            val cxPx = r.cx * coordToInputPx
            val cyPx = r.cy * coordToInputPx
            val wPx = r.w * coordToInputPx
            val hPx = r.h * coordToInputPx

            val inX1 = cxPx - wPx * 0.5f
            val inY1 = cyPx - hPx * 0.5f
            val inX2 = cxPx + wPx * 0.5f
            val inY2 = cyPx + hPx * 0.5f

            val x1 = (((inX1 - transform.padX) * invScale) * invFrameW).coerceIn(0f, 1f)
            val y1 = (((inY1 - transform.padY) * invScale) * invFrameH).coerceIn(0f, 1f)
            val x2 = (((inX2 - transform.padX) * invScale) * invFrameW).coerceIn(0f, 1f)
            val y2 = (((inY2 - transform.padY) * invScale) * invFrameH).coerceIn(0f, 1f)

            if (x2 - x1 <= 0.01f || y2 - y1 <= 0.01f) return@mapNotNull null

            val prompt = prompts.getOrElse(r.cls) { "stairs" }
            val (label, direction) = normalizePromptLabel(prompt)
            StairDetectionResult(
                label = label,
                rawPrompt = prompt,
                direction = direction,
                score = r.score,
                x1 = x1,
                y1 = y1,
                x2 = x2,
                y2 = y2
            )
        }

        return nms(mapped, iouThreshold)
    }

    fun nms(results: List<StairDetectionResult>, iouThreshold: Float): List<StairDetectionResult> {
        if (results.size <= 1) return results
        val kept = ArrayList<StairDetectionResult>(results.size)
        for (r in results.sortedByDescending { it.score }) {
            val rDet = r.toDetection()
            if (kept.none { Detector.iou(it.toDetection(), rDet) > iouThreshold }) {
                kept.add(r)
            }
        }
        return kept
    }
}
