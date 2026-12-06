package com.visionassistant.app

import android.graphics.Bitmap
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.Text
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions

data class OcrResult(
    val text: String,
    val guidance: String?,
    val success: Boolean
)

/** On-device OCR (ML Kit, Latin script) with camera framing & low-light guidance. */
class TextReader {
    private val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    fun read(frame: Bitmap, meanLuma: Float = 128f, onResult: (OcrResult) -> Unit) {
        recognizer.process(InputImage.fromBitmap(frame, 0))
            .addOnSuccessListener { visionText ->
                val cleaned = visionText.text.replace("\n", ". ").trim()
                val guidance = framingGuidance(visionText, frame.width, frame.height, cleaned.isBlank(), meanLuma)
                if (cleaned.isBlank()) {
                    onResult(OcrResult("", guidance ?: "I could not find any text. Move closer and hold steady.", false))
                } else {
                    onResult(OcrResult(cleaned, guidance, true))
                }
            }
            .addOnFailureListener {
                onResult(OcrResult("", "Text reading failed. Please try again.", false))
            }
    }

    private fun framingGuidance(
        visionText: Text,
        w: Int,
        h: Int,
        empty: Boolean,
        meanLuma: Float
    ): String? {
        if (empty) {
            return if (meanLuma < 45f) {
                "Too dark to read clearly. Turn on a light or move to a brighter place."
            } else {
                "I could not find any text. Move closer and hold steady."
            }
        }
        val boxes = visionText.textBlocks.mapNotNull { it.boundingBox }
        if (boxes.isEmpty()) return null
        val marginX = (w * 0.03f).toInt()
        val marginY = (h * 0.03f).toInt()
        val cutLeft = boxes.any { it.left <= marginX }
        val cutRight = boxes.any { it.right >= w - marginX }
        val cutTop = boxes.any { it.top <= marginY }
        val cutBottom = boxes.any { it.bottom >= h - marginY }

        return when {
            cutLeft && !cutRight -> "Text may be cut off on the left. Move the phone slightly left."
            cutRight && !cutLeft -> "Text may be cut off on the right. Move the phone slightly right."
            cutLeft && cutRight -> "Text may be too close. Pull the phone back slightly."
            cutTop && !cutBottom -> "Text may be cut off at the top. Tilt the phone slightly up."
            cutBottom && !cutTop -> "Text may be cut off at the bottom. Tilt the phone slightly down."
            else -> null
        }
    }
}
