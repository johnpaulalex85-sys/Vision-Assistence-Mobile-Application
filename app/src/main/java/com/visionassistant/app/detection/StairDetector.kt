package com.visionassistant.app.detection

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Collections

data class StairDetectorConfig(
    val modelAsset: String = "stairs_world.onnx",
    val labelsAsset: String = "stairs_world_labels.txt",
    val inputSize: Int = 320,
    val confThreshold: Float = 0.30f,
    val iouThreshold: Float = 0.45f,
    val numThreads: Int = 2
)

/**
 * Independent ONNX Runtime YOLO-World stair detector.
 * Completely isolated from TFLite models and Detector.kt; failures disable only stair detection.
 */
class StairDetector(
    context: Context,
    val config: StairDetectorConfig = StairDetectorConfig()
) {
    private val appContext = context.applicationContext
    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var inputName: String = "images"
    private var prompts: List<String> = emptyList()
    private var size: Int = config.inputSize
    private var closed = false

    private var letterboxBitmap: Bitmap? = null
    private var letterboxCanvas: Canvas? = null
    private val dstRect = RectF()
    private val drawPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private var pixels: IntArray = IntArray(0)
    private var chwData: FloatArray = FloatArray(0)
    private var inputBuffer: FloatBuffer? = null
    private var inputShape: LongArray = longArrayOf(1L, 3L, size.toLong(), size.toLong())

    @Volatile
    var available: Boolean = false
        private set

    @Volatile
    var initError: String? = null
        private set

    @Volatile
    var inferenceFailures: Int = 0
        private set

    init {
        initialize()
    }

    private fun initialize() {
        try {
            val loadedLabels = appContext.assets.open(config.labelsAsset).bufferedReader().useLines { lines ->
                lines.map { it.trim() }.filter { it.isNotEmpty() }.toList()
            }
            if (loadedLabels.isEmpty()) {
                initError = "Empty stair labels asset: ${config.labelsAsset}"
                Log.w(TAG, initError!!)
                return
            }
            if (!assetExists(config.modelAsset)) {
                initError = "Optional stair model asset not found: ${config.modelAsset}"
                Log.i(TAG, initError!!)
                return
            }

            val cachedModel = cacheAssetToDisk(config.modelAsset)
            val ortEnv = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(config.numThreads)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val ortSession = ortEnv.createSession(cachedModel.absolutePath, opts)

            val firstInput = ortSession.inputInfo.entries.firstOrNull()
            val resolvedName = firstInput?.key ?: "images"
            val tensorInfo = firstInput?.value?.info as? TensorInfo
            val shape = tensorInfo?.shape
            val modelH = if (shape != null && shape.size >= 4 && shape[2] > 0L) shape[2].toInt() else config.inputSize

            env = ortEnv
            session = ortSession
            inputName = resolvedName
            prompts = loadedLabels
            size = modelH
            inputShape = longArrayOf(1L, 3L, size.toLong(), size.toLong())

            val lb = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
            letterboxBitmap = lb
            letterboxCanvas = Canvas(lb)
            pixels = IntArray(size * size)
            chwData = FloatArray(3 * size * size)
            inputBuffer = ByteBuffer.allocateDirect(4 * 3 * size * size)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()

            available = true
            Log.i(TAG, "YOLO-World stair detector ready (${config.modelAsset}, ${size}x$size, labels=${prompts.size})")
        } catch (t: Throwable) {
            available = false
            initError = "${t.javaClass.simpleName}: ${t.message}"
            Log.w(TAG, "Failed to initialize YOLO-World stair detector; disabling safely: $initError")
            closeResourcesOnly()
        }
    }

    private fun assetExists(name: String): Boolean = try {
        appContext.assets.open(name).use { true }
    } catch (_: Exception) {
        false
    }

    private fun cacheAssetToDisk(assetName: String): File {
        val dir = File(appContext.noBackupFilesDir, "stairs_world_cache").apply { mkdirs() }
        val target = File(dir, assetName)
        val assetLen = try {
            appContext.assets.openFd(assetName).use { it.declaredLength }
        } catch (_: Exception) {
            -1L
        }
        if (target.exists() && assetLen > 0L && target.length() == assetLen) {
            return target
        }
        val tmp = File(dir, "$assetName.tmp")
        appContext.assets.open(assetName).use { input ->
            tmp.outputStream().use { output -> input.copyTo(output) }
        }
        if (target.exists()) target.delete()
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
        return target
    }

    @Synchronized
    fun detect(frame: Bitmap, confOverride: Float = config.confThreshold): List<StairDetectionResult> {
        if (closed || !available) return emptyList()
        val ortEnv = env ?: return emptyList()
        val ortSession = session ?: return emptyList()
        val lb = letterboxBitmap ?: return emptyList()
        val canvas = letterboxCanvas ?: return emptyList()
        val buf = inputBuffer ?: return emptyList()

        return try {
            val frameW = frame.width.coerceAtLeast(1)
            val frameH = frame.height.coerceAtLeast(1)
            val transform = LetterboxTransform.compute(frameW, frameH, size)

            canvas.drawColor(LETTERBOX_COLOR)
            val newW = frameW * transform.scale
            val newH = frameH * transform.scale
            dstRect.set(
                transform.padX,
                transform.padY,
                transform.padX + newW,
                transform.padY + newH
            )
            canvas.drawBitmap(frame, null, dstRect, drawPaint)

            lb.getPixels(pixels, 0, size, 0, 0, size, size)
            val planeSize = size * size
            val plane2 = planeSize * 2
            val inv255 = 1f / 255f
            for (i in 0 until planeSize) {
                val p = pixels[i]
                chwData[i] = ((p shr 16) and 0xFF) * inv255
                chwData[planeSize + i] = ((p shr 8) and 0xFF) * inv255
                chwData[plane2 + i] = (p and 0xFF) * inv255
            }
            buf.rewind()
            buf.put(chwData)
            buf.rewind()

            var inputTensor: OnnxTensor? = null
            var result: OrtSession.Result? = null
            try {
                inputTensor = OnnxTensor.createTensor(ortEnv, buf, inputShape)
                result = ortSession.run(Collections.singletonMap(inputName, inputTensor))
                val outVal = result[0] as? OnnxTensor ?: return emptyList()
                val outInfo = outVal.info
                val outShape = outInfo.shape
                if (outShape.size < 3) return emptyList()
                val dim1 = outShape[1].toInt()
                val dim2 = outShape[2].toInt()
                val outBuf = outVal.floatBuffer ?: return emptyList()
                val flat = FloatArray(outBuf.remaining())
                outBuf.get(flat)

                StairOutputParser.parse(
                    flatOutput = flat,
                    dim1 = dim1,
                    dim2 = dim2,
                    prompts = prompts,
                    confThreshold = confOverride,
                    iouThreshold = config.iouThreshold,
                    transform = transform,
                    frameWidth = frameW,
                    frameHeight = frameH
                )
            } finally {
                try { result?.close() } catch (_: Throwable) {}
                try { inputTensor?.close() } catch (_: Throwable) {}
            }
        } catch (t: Throwable) {
            inferenceFailures++
            if (inferenceFailures <= 3) {
                Log.w(TAG, "Stair inference error (#$inferenceFailures): ${t.message}")
            }
            emptyList()
        }
    }

    @Synchronized
    fun close() {
        if (closed) return
        closed = true
        available = false
        closeResourcesOnly()
    }

    private fun closeResourcesOnly() {
        try { session?.close() } catch (_: Throwable) {}
        session = null
        env = null
        try { letterboxBitmap?.recycle() } catch (_: Throwable) {}
        letterboxBitmap = null
        letterboxCanvas = null
        inputBuffer = null
    }

    companion object {
        private const val TAG = "StairDetector"
        private val LETTERBOX_COLOR = Color.rgb(114, 114, 114)
    }
}
