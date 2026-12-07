package com.visionassistant.app.detection

import android.content.Context
import android.graphics.Bitmap
import android.os.Process
import android.os.SystemClock
import com.visionassistant.app.Detection
import com.visionassistant.app.Detector
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Pure-Kotlin 2-of-3 temporal stabilizer for stair detections with hysteresis and
 * 1-frame fast-track when stairs fill a large/low region of the frame.
 */
class StairTemporalTracker(
    private val entryConf: Float = 0.30f,
    private val hysteresisMargin: Float = 0.06f
) {
    private data class Track(
        var lastResult: StairDetectionResult,
        val hits: ArrayDeque<Boolean> = ArrayDeque(WINDOW_SIZE),
        var confirmed: Boolean = false,
        var missCount: Int = 0
    ) {
        fun recordHit(r: StairDetectionResult) {
            lastResult = r
            missCount = 0
            if (hits.size >= WINDOW_SIZE) hits.removeFirst()
            hits.addLast(true)
        }

        fun recordMiss() {
            missCount++
            if (hits.size >= WINDOW_SIZE) hits.removeFirst()
            hits.addLast(false)
        }
    }

    private val tracks = ArrayList<Track>()

    @Synchronized
    fun update(rawResults: List<StairDetectionResult>): List<StairDetectionResult> {
        val matched = HashSet<Int>()
        val unmatched = ArrayList<StairDetectionResult>()
        val exitConf = (entryConf - hysteresisMargin).coerceAtLeast(0.15f)

        for (r in rawResults.sortedByDescending { it.score }) {
            val idx = findBestTrack(r, matched)
            if (idx >= 0) {
                val track = tracks[idx]
                val req = if (track.confirmed) exitConf else entryConf
                if (r.score >= req) {
                    track.recordHit(r)
                    if (!track.confirmed && (isImmediateClose(r) || track.hits.count { it } >= CONFIRM_HITS)) {
                        track.confirmed = true
                    }
                    matched.add(idx)
                }
            } else if (r.score >= entryConf) {
                unmatched.add(r)
            }
        }

        val it = tracks.listIterator()
        while (it.hasNext()) {
            val idx = it.nextIndex()
            val track = it.next()
            if (idx !in matched) {
                track.recordMiss()
                if (track.missCount > MAX_HOLD_MISSES) it.remove()
            }
        }

        for (r in unmatched) {
            val t = Track(lastResult = r)
            t.recordHit(r)
            if (isImmediateClose(r)) t.confirmed = true
            tracks.add(t)
        }

        return tracks.filter { it.confirmed }.map { it.lastResult }
    }

    @Synchronized
    fun clear() {
        tracks.clear()
    }

    private fun findBestTrack(r: StairDetectionResult, alreadyMatched: Set<Int>): Int {
        val rDet = r.toDetection()
        val rCx = (r.x1 + r.x2) * 0.5f
        val rCy = (r.y1 + r.y2) * 0.5f
        var bestIdx = -1
        var bestScore = 0f
        for (i in tracks.indices) {
            if (i in alreadyMatched) continue
            val t = tracks[i].lastResult
            val iou = Detector.iou(t.toDetection(), rDet)
            val dx = ((t.x1 + t.x2) * 0.5f) - rCx
            val dy = ((t.y1 + t.y2) * 0.5f) - rCy
            val distSq = dx * dx + dy * dy
            if (iou >= MATCH_IOU || distSq <= MATCH_CENTER_DIST_SQ) {
                val score = iou + (1f - distSq)
                if (score > bestScore) {
                    bestScore = score
                    bestIdx = i
                }
            }
        }
        return bestIdx
    }

    private fun isImmediateClose(r: StairDetectionResult): Boolean {
        val h = r.y2 - r.y1
        val area = (r.x2 - r.x1) * h
        return h >= IMMEDIATE_CLOSE_HEIGHT || r.y2 >= IMMEDIATE_CLOSE_BOTTOM || area >= IMMEDIATE_CLOSE_AREA
    }

    companion object {
        const val WINDOW_SIZE = 3
        const val CONFIRM_HITS = 2
        const val MAX_HOLD_MISSES = 2
        const val IMMEDIATE_CLOSE_HEIGHT = 0.38f
        const val IMMEDIATE_CLOSE_BOTTOM = 0.84f
        const val IMMEDIATE_CLOSE_AREA = 0.22f
        private const val MATCH_IOU = 0.22f
        private const val MATCH_CENTER_DIST_SQ = 0.22f * 0.22f
    }
}

/**
 * Coordinates the independent YOLO-World stair detector on its own low-priority background
 * thread with non-blocking frame skipping, adaptive overload backoff, and clean shutdown.
 */
class StairDetectionManager(
    context: Context,
    private val config: StairDetectorConfig = StairDetectorConfig()
) {
    private val appContext = context.applicationContext
    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread({
            try {
                Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
            } catch (_: Throwable) {}
            r.run()
        }, "YoloWorldStairThread").apply { priority = Thread.MIN_PRIORITY + 1 }
    }

    private val busy = AtomicBoolean(false)
    private val tracker = StairTemporalTracker(entryConf = config.confThreshold)

    @Volatile
    private var detector: StairDetector? = null

    @Volatile
    private var closed = false

    @Volatile
    var enabled: Boolean = true
        set(value) {
            field = value
            if (!value) {
                latestResults = emptyList()
                latestDetections = emptyList()
                tracker.clear()
            }
        }

    @Volatile
    var latestResults: List<StairDetectionResult> = emptyList()
        private set

    @Volatile
    var latestDetections: List<Detection> = emptyList()
        private set

    @Volatile
    var lastInferMs: Double = 0.0
        private set

    @Volatile
    private var lastSubmitMs: Long = 0L

    @Volatile
    private var effectiveIntervalMs: Long = BASE_INTERVAL_MS

    @Volatile
    private var effectiveStride: Int = BASE_STRIDE

    val available: Boolean
        get() = !closed && (detector?.available == true)

    val statusNote: String
        get() = when {
            !enabled -> ""
            detector == null -> ""
            detector?.available != true -> ""
            lastInferMs > SLOW_INFER_MS -> "Stairs 1/$effectiveStride"
            else -> ""
        }

    init {
        // Initialize ONNX Runtime session asynchronously so app startup is not delayed.
        executor.execute {
            if (closed) return@execute
            val created = try {
                StairDetector(appContext, config)
            } catch (_: Throwable) {
                null
            }
            if (closed) {
                created?.close()
            } else {
                detector = created
            }
        }
    }

    /**
     * Schedules stair detection without blocking the camera analysis thread.
     * Drops the frame immediately if disabled, busy, initializing, or within cooldown.
     */
    fun submitFrame(frame: Bitmap, frameIndex: Int, currentFps: Float) {
        if (closed || !enabled) return
        val det = detector ?: return
        if (!det.available) return
        if (frameIndex % effectiveStride != 0) return

        val now = SystemClock.elapsedRealtime()
        if (now - lastSubmitMs < effectiveIntervalMs) return
        if (!busy.compareAndSet(false, true)) return

        lastSubmitMs = now
        executor.execute {
            try {
                if (closed || !enabled) return@execute
                val t0 = SystemClock.elapsedRealtimeNanos()
                val raw = det.detect(frame, (config.confThreshold - 0.06f).coerceAtLeast(0.15f))
                val inferMs = (SystemClock.elapsedRealtimeNanos() - t0) / 1_000_000.0
                lastInferMs = inferMs
                adaptSchedule(inferMs, currentFps)

                val confirmed = tracker.update(raw)
                latestResults = confirmed
                latestDetections = confirmed.map { it.toDetection() }
            } catch (_: Throwable) {
                // Isolate stair failures completely from the rest of the camera pipeline.
            } finally {
                busy.set(false)
            }
        }
    }

    /**
     * Single-frame stair check for voice query ("are there stairs?"), executed synchronously on caller's background thread.
     */
    fun detectSingleFrame(frame: Bitmap): List<Detection> {
        if (closed || !enabled) return emptyList()
        val det = detector ?: return emptyList()
        if (!det.available) return emptyList()
        return det.detect(frame, config.confThreshold).map { it.toDetection() }
    }

    private fun adaptSchedule(inferMs: Double, currentFps: Float) {
        if (inferMs > VERY_SLOW_INFER_MS || (currentFps > 0f && currentFps < 6f)) {
            effectiveStride = MAX_STRIDE
            effectiveIntervalMs = MAX_INTERVAL_MS
        } else if (inferMs > SLOW_INFER_MS || (currentFps > 0f && currentFps < 10f)) {
            effectiveStride = MEDIUM_STRIDE
            effectiveIntervalMs = MEDIUM_INTERVAL_MS
        } else {
            effectiveStride = BASE_STRIDE
            effectiveIntervalMs = BASE_INTERVAL_MS
        }
    }

    fun close() {
        closed = true
        enabled = false
        executor.shutdown()
        detector?.close()
        detector = null
    }

    companion object {
        private const val BASE_STRIDE = 3
        private const val MEDIUM_STRIDE = 5
        private const val MAX_STRIDE = 8

        private const val BASE_INTERVAL_MS = 280L
        private const val MEDIUM_INTERVAL_MS = 450L
        private const val MAX_INTERVAL_MS = 750L

        private const val SLOW_INFER_MS = 140.0
        private const val VERY_SLOW_INFER_MS = 240.0
    }
}
