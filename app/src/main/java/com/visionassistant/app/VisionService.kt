package com.visionassistant.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.BatteryManager
import android.os.Binder
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.util.Size
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import com.visionassistant.app.detection.StairTemporalTracker
import com.visionassistant.app.detection.YoloWorldDetector
import com.visionassistant.stairs.ClipResult
import com.visionassistant.stairs.ClipSceneClassifier
import com.visionassistant.stairs.StairDirection
import com.visionassistant.stairs.StairFusion
import com.visionassistant.stairs.StairVerdict
import com.visionassistant.stairs.StairsDetector
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

data class UiState(
    val detections: List<Detection>,
    val frameWidth: Int,
    val frameHeight: Int,
    val statusText: String,
    val alertsOn: Boolean,
    val practiceMode: Boolean,
    val introStep: IntroStep? = null,
    val wallDanger: DangerLevel = DangerLevel.NONE
)

/**
 * Foreground service hosting the camera, ML pipeline, speech, haptics, media button,
 * and motion sensors so Vision Assistant keeps protecting the user even with the screen off.
 */
class VisionService : Service(), LifecycleOwner {

    inner class LocalBinder : Binder() {
        fun service(): VisionService = this@VisionService
    }

    private val binder = LocalBinder()
    private lateinit var lifecycleRegistry: LifecycleRegistry
    override val lifecycle: Lifecycle get() = lifecycleRegistry

    private val main = Handler(Looper.getMainLooper())
    private lateinit var analysisExecutor: ExecutorService
    private lateinit var hazardExecutor: ExecutorService
    private lateinit var clipExecutor: ExecutorService
    private lateinit var bgExecutor: ExecutorService

    private var detector: YoloWorldDetector? = null
    private var hazardDetector: HazardDetector? = null
    private var stairsDetector: StairsDetector? = null
    private var clipClassifier: ClipSceneClassifier? = null
    private val stairTracker = StairTemporalTracker()
    private val stairFusion = StairFusion()
    private val walls = WallDetector()
    private val engine = HazardEngine()
    private lateinit var speaker: Speaker
    private lateinit var feedback: FeedbackEngine
    private lateinit var textReader: TextReader
    private lateinit var barcodeReader: BarcodeReader
    private lateinit var labelReader: LabelReader
    private lateinit var currencyRecognizer: CurrencyRecognizer
    private lateinit var faces: FaceRecognizer
    private lateinit var voice: VoiceController
    private var mediaButtons: MediaButtonHandler? = null
    private var motion: MotionMonitor? = null
    private var wakeLock: PowerManager.WakeLock? = null

    private var cameraProvider: ProcessCameraProvider? = null
    private var previewUseCase: Preview? = null
    private var camera: Camera? = null
    private var pendingPreviewView: PreviewView? = null
    private var cameraStarted = false

    @Volatile private var latestFrame: Bitmap? = null
    @Volatile private var latestLuma: Float = 128f
    @Volatile private var latestDets: List<Detection> = emptyList()
    @Volatile private var latestCustomHazards: List<Detection> = emptyList()
    @Volatile private var latestWall: WallResult? = null
    @Volatile private var latestWallDanger: DangerLevel = DangerLevel.NONE
    @Volatile private var lastClipResult: ClipResult? = null
    private val hazardBusy = AtomicBoolean(false)
    private val clipBusy = AtomicBoolean(false)
    private val clipClosing = AtomicBoolean(false)
    @Volatile var alertsOn: Boolean = true
        private set
    @Volatile var practiceMode: Boolean = false
        private set
    @Volatile var introPlaying: Boolean = false
        private set
    @Volatile private var continuousListening = false
    @Volatile private var awaitingName = false
    @Volatile private var quietUntil = 0L

    private var launchIntroStarted = false
    private var introToken = 0L
    @Volatile private var currentIntroStep: IntroStep? = null

    private var autoTorch = true
    private var torchForcedOn = false
    private var torchOn = false
    private var darkTorchFrames = 0
    private var brightTorchFrames = 0
    private var coveredFrames = 0
    private var lastCoveredWarnMs = 0L
    private var lastBatteryCheckMs = 0L
    private var lastBatteryWarnMs = 0L

    private val faceBusy = AtomicBoolean(false)
    private var lastFaceRun = 0L
    private val faceSpoken = HashMap<String, Long>()

    private enum class ActiveTool { NONE, BARCODE, COLOUR, CURRENCY }
    @Volatile private var activeTool = ActiveTool.NONE
    private var toolDeadlineMs = 0L
    private val toolFrameBusy = AtomicBoolean(false)
    private val colourSamples = ArrayList<ColourSample>(4)
    private var colourWarmupFrames = 0
    private var colourTorchTried = false
    private var currencySession: CurrencyRecognizer.VoteSession? = null
    private var selectedToolIndex = 0

    private var frameIndex = 0
    private var lastFrameMs = 0L
    private var fps = 0f

    var onUiUpdate: ((UiState) -> Unit)? = null
    private var lastStatus = "Starting..."

    override fun onCreate() {
        super.onCreate()
        lifecycleRegistry = LifecycleRegistry(this)
        lifecycleRegistry.currentState = Lifecycle.State.CREATED

        analysisExecutor = Executors.newSingleThreadExecutor()
        hazardExecutor = Executors.newSingleThreadExecutor { r ->
            Thread({
                Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
                r.run()
            }, "HazardDetectorThread").apply { priority = Thread.MIN_PRIORITY + 1 }
        }
        clipExecutor = Executors.newSingleThreadExecutor { r ->
            Thread({
                Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND)
                r.run()
            }, "ClipSceneThread").apply { priority = Thread.MIN_PRIORITY + 1 }
        }
        bgExecutor = Executors.newSingleThreadExecutor()
        speaker = Speaker(this)
        feedback = FeedbackEngine(this)
        textReader = TextReader()
        barcodeReader = BarcodeReader(this)
        labelReader = LabelReader(this, textReader)
        currencyRecognizer = CurrencyRecognizer(this)
        faces = FaceRecognizer(this, bgExecutor)
        voice = VoiceController(
            this,
            onText = { handleCommand(it) },
            onError = { msg, _ ->
                feedback.playError()
                say(msg) { maybeContinueListening() }
            }
        )

        mediaButtons = MediaButtonHandler(
            this,
            onSinglePress = {
                stopIntroIfPlaying()
                listen()
            },
            onDoublePress = {
                stopIntroIfPlaying()
                describe()
            },
            onImmediatePress = { stopIntroIfPlaying() }
        )

        motion = MotionMonitor(
            this,
            onShake = {
                stopIntroIfPlaying()
                feedback.playTick()
                describe(prefix = "Emergency check. ")
            },
            onTiltWarning = { msg ->
                if (alertsOn && !voice.listening && !awaitingName && !practiceMode && !introPlaying) {
                    speaker.alert(msg, false)
                }
            }
        ).also { it.start() }

        val pm = getSystemService(POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "VisionAssistant::ScanLock").apply {
            setReferenceCounted(false)
            acquire(60 * 60 * 1000L) // renewed/released on destroy
        }

        detector = try { YoloWorldDetector(this).takeIf { it.available } } catch (_: Throwable) { null }
        hazardDetector = HazardDetector(this)
        stairsDetector = StairsDetector.create(this)
        clipExecutor.execute {
            if (!clipClosing.get()) {
                clipClassifier = ClipSceneClassifier.create(this)
            }
        }
        createNotificationChannel()

        lifecycleRegistry.currentState = Lifecycle.State.STARTED
        lifecycleRegistry.currentState = Lifecycle.State.RESUMED

        announceStartup()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_TOGGLE_ALERTS -> setAlerts(!alertsOn)
            ACTION_STOP_SERVICE -> {
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
                return START_NOT_STICKY
            }
        }
        startAsForeground()
        return START_STICKY
    }

    override fun onBind(intent: Intent?): IBinder = binder

    private fun startAsForeground() {
        val notification = buildNotification()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun createNotificationChannel() {
        val nm = getSystemService(NotificationManager::class.java)
        val ch = NotificationChannel(
            CHANNEL_ID,
            "Vision Assistant Active",
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "Keeps obstacle detection and voice commands active with screen off."
            setShowBadge(false)
        }
        nm.createNotificationChannel(ch)
    }

    private fun buildNotification(): Notification {
        val openIntent = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val toggleIntent = PendingIntent.getService(
            this, 1, Intent(this, VisionService::class.java).setAction(ACTION_TOGGLE_ALERTS),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val stopIntent = PendingIntent.getService(
            this, 2, Intent(this, VisionService::class.java).setAction(ACTION_STOP_SERVICE),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val alertActionTitle = if (alertsOn) "Pause alerts" else "Resume alerts"
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle("Vision Assistant active")
            .setContentText(if (alertsOn) "Scanning for obstacles ($lastStatus)" else "Hazard alerts paused")
            .setOngoing(true)
            .setContentIntent(openIntent)
            .addAction(0, alertActionTitle, toggleIntent)
            .addAction(0, "Stop", stopIntent)
            .build()
    }

    private fun refreshNotification() {
        val nm = getSystemService(NotificationManager::class.java)
        nm.notify(NOTIFICATION_ID, buildNotification())
    }

    private fun announceStartup() {
        if (launchIntroStarted) return
        launchIntroStarted = true

        if (detector == null) {
            lastStatus = "Model missing: put yolo_world.onnx in app/src/main/assets"
            feedback.playError()
            say("The detection model is missing.")
            return
        }
        val prefs = getSharedPreferences("vision_prefs", Context.MODE_PRIVATE)
        val firstRun = !prefs.getBoolean(KEY_ONBOARDING_DONE, false)
        val shortIntroEnabled = prefs.getBoolean(KEY_SHORT_INTRO, true)
        when {
            firstRun -> {
                prefs.edit().putBoolean(KEY_ONBOARDING_DONE, true).apply()
                say("$READY_LINE $GESTURE_GUIDE")
            }
            shortIntroEnabled -> startShortIntro()
            else -> say(READY_LINE)
        }
    }

    fun startShortIntro() {
        main.post {
            val token = ++introToken
            introPlaying = true
            quietUntil = SystemClock.elapsedRealtime() + SHORT_INTRO_STEPS.size * 5000L
            playIntroStep(0, token)
        }
    }

    private fun playIntroStep(index: Int, token: Long) {
        if (!introPlaying || token != introToken) return
        if (index >= SHORT_INTRO_STEPS.size) {
            introPlaying = false
            currentIntroStep = null
            quietUntil = 0L
            emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
            return
        }
        val step = SHORT_INTRO_STEPS[index]
        currentIntroStep = step
        quietUntil = SystemClock.elapsedRealtime() + (SHORT_INTRO_STEPS.size - index) * 5000L
        emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
        speaker.speak(step.text, interrupt = (index == 0), remember = true) {
            playIntroStep(index + 1, token)
        }
    }

    fun stopIntroIfPlaying(): Boolean {
        if (!introPlaying) return false
        introToken++
        introPlaying = false
        currentIntroStep = null
        quietUntil = 0L
        speaker.stop()
        emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
        return true
    }

    fun ensureCameraStarted() {
        if (cameraStarted) return
        cameraStarted = true
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            try {
                val provider = future.get()
                cameraProvider = provider
                val preview = Preview.Builder().build().also { p ->
                    pendingPreviewView?.let { pv -> p.setSurfaceProvider(pv.surfaceProvider) }
                }
                previewUseCase = preview
                @Suppress("DEPRECATION")
                val analysis = ImageAnalysis.Builder()
                    .setTargetResolution(Size(480, 360))
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                analysis.setAnalyzer(analysisExecutor) { analyze(it) }
                provider.unbindAll()
                camera = provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                lastStatus = "Scanning (${detector?.delegateName ?: "CPU"})..."
                emitUi(latestDets, latestWallDanger, 1, 1)
            } catch (_: Exception) {
                cameraStarted = false
                lastStatus = "Camera failed to start."
                feedback.playError()
                say("Could not start the camera.")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    fun attachPreview(previewView: PreviewView) {
        pendingPreviewView = previewView
        previewUseCase?.setSurfaceProvider(previewView.surfaceProvider)
        emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
    }

    fun detachPreview() {
        pendingPreviewView = null
        previewUseCase?.setSurfaceProvider(null)
    }

    private fun analyze(image: ImageProxy) {
        try {
            val det = detector ?: return
            val raw = image.toBitmap()
            val rot = image.imageInfo.rotationDegrees
            val frame = if (rot == 0) raw else {
                val m = Matrix().apply { postRotate(rot.toFloat()) }
                Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true).also { raw.recycle() }
            }

            frameIndex++
            val luma = walls.estimateLuma(frame)
            latestLuma = luma

            val rawAll = det.detect(frame)
            val (rawWorldStairs, cocoDets) = rawAll.partition { HazardEngine.isStairLabel(it.label) }
            val tfliteStairs = stairsDetector?.detect(frame).orEmpty().map { s ->
                Detection(
                    label = s.label,
                    score = s.score,
                    x1 = s.box.left.coerceIn(0f, 1f),
                    y1 = s.box.top.coerceIn(0f, 1f),
                    x2 = s.box.right.coerceIn(0f, 1f),
                    y2 = s.box.bottom.coerceIn(0f, 1f)
                )
            }
            val yoloStairScore = maxOf(
                rawWorldStairs.maxOfOrNull { it.score } ?: 0f,
                tfliteStairs.maxOfOrNull { it.score } ?: 0f
            )
            val clip = clipClassifier
            if (clip != null && frameIndex % 3 == 0 && !clipClosing.get() && !clipBusy.getAndSet(true)) {
                clipExecutor.execute {
                    try {
                        if (!clipClosing.get()) {
                            lastClipResult = clip.classify(frame)
                        }
                    } finally {
                        clipBusy.set(false)
                    }
                }
            }
            val stairVerdict = stairFusion.update(yoloStairScore, lastClipResult)

            val trackedWorldStairs = stairTracker.update(rawWorldStairs)
            val worldStairs = if (stairVerdict.stairs && stairVerdict.direction != StairDirection.UNKNOWN) {
                val dirLabel = if (stairVerdict.direction == StairDirection.DOWN) "stairs_down" else "stairs_up"
                trackedWorldStairs.map { d -> if (d.label == "stairs") d.copy(label = dirLabel) else d }
            } else {
                trackedWorldStairs
            }
            // Dispatch optional HazardDetector on its lower-priority thread according to speed gate stride.
            val hd = hazardDetector
            if (hd != null && hd.shouldRunOnFrame(frameIndex, fps) && !hazardBusy.getAndSet(true)) {
                val fpsSnapshot = fps
                hazardExecutor.execute {
                    try {
                        latestCustomHazards = hd.detectAndTrack(frame, fpsSnapshot)
                    } finally {
                        hazardBusy.set(false)
                    }
                }
            }
            val customHazards = if (hd == null || hd.gateState == HazardDetector.GateState.DISABLED) {
                emptyList()
            } else {
                latestCustomHazards
            }
            val baseCustomHazards = mergeCustomHazards(customHazards, tfliteStairs)
            val mergedCustomHazards = mergeCustomHazards(baseCustomHazards, worldStairs)
            val filteredCoco = engine.suppressCocoFalseBenchForStairs(cocoDets, mergedCustomHazards)
            val allDets = if (mergedCustomHazards.isEmpty()) filteredCoco else filteredCoco + mergedCustomHazards
            val wall = if (frameIndex % 3 == 1 || latestWall == null) {
                walls.detect(frame, allDets)
            } else {
                latestWall
            }

            latestFrame = frame
            latestDets = allDets
            latestWall = wall

            val now = SystemClock.elapsedRealtime()
            handleLightingAndSafety(luma, now)
            processActiveToolFrame(frame, now)

            val alert = engine.evaluate(allDets, now)
                ?: (if (stairVerdict.stairs && mergedCustomHazards.none { HazardEngine.isStairLabel(it.label) }) {
                    engine.evaluateStairVerdict(stairVerdict, now)
                } else {
                    null
                })
                ?: wall?.let { engine.evaluateWall(it, now) }
            if (introPlaying) {
                if (alert != null && alert.isCustomHazard && alert.urgent) {
                    stopIntroIfPlaying()
                    engine.notifySpoken(alert, now)
                    feedback.playCustomHazardCue(alert.label, alert.zone, urgent = true)
                    speaker.alert(alert.message, urgent = true)
                }
            } else if (alertsOn && !voice.listening && !awaitingName && !practiceMode) {
                if (alert != null && (alert.urgent || (activeTool == ActiveTool.NONE && now >= quietUntil))) {
                    engine.notifySpoken(alert, now)
                    if (alert.isCustomHazard) {
                        feedback.playCustomHazardCue(alert.label, alert.zone, alert.urgent)
                    } else {
                        feedback.playObstacleCue(alert.zone, alert.urgent)
                    }
                    speaker.alert(alert.message, alert.urgent)
                }
                if (activeTool == ActiveTool.NONE) {
                    maybeIdentifyFaces(frame, filteredCoco, now)
                }
            }

            val flaggedDets = engine.annotateDanger(allDets, now)
            val wallDanger = engine.wallDanger(wall, now)
            latestDets = flaggedDets
            latestWallDanger = wallDanger

            if (lastFrameMs != 0L) {
                val inst = 1000f / (now - lastFrameMs).coerceAtLeast(1)
                fps = if (fps == 0f) inst else fps * 0.85f + inst * 0.15f
            }
            lastFrameMs = now
            val modeTag = buildString {
                if (practiceMode) append("PRACTICE | ")
                if (!alertsOn) append("PAUSED | ")
                if (torchOn) append("TORCH | ")
            }
            val nearCount = flaggedDets.count { it.danger != DangerLevel.NONE }
            val objWord = if (flaggedDets.size == 1) "object" else "objects"
            val nearPart = if (nearCount > 0) ", $nearCount near" else ""
            val wallPart = if (wallDanger != DangerLevel.NONE) " + wall" else ""
            val gateNote = hd?.metricsNote.orEmpty()
            val gatePart = if (gateNote.isNotBlank()) " | $gateNote" else ""
            lastStatus = "$modeTag${flaggedDets.size} $objWord$nearPart$wallPart | ${"%.1f".format(fps)} FPS (${det.delegateName})$gatePart"
            emitUi(flaggedDets, wallDanger, frame.width, frame.height)
        } finally {
            image.close()
        }
    }

    private fun emitUi(dets: List<Detection>, wallDanger: DangerLevel, w: Int, h: Int) {
        val state = UiState(dets, w, h, lastStatus, alertsOn, practiceMode, currentIntroStep, wallDanger)
        main.post { onUiUpdate?.invoke(state) }
    }

    private fun handleLightingAndSafety(luma: Float, now: Long) {
        // Covered lens / pitch dark check
        if (luma < 12f) {
            coveredFrames++
            if (coveredFrames == 6 && now - lastCoveredWarnMs > 22_000L && now >= quietUntil && !introPlaying) {
                lastCoveredWarnMs = now
                if (alertsOn && !practiceMode) {
                    feedback.playError()
                    speaker.alert("Camera lens may be covered or pitch dark.", false)
                }
            }
        } else {
            coveredFrames = 0
        }

        // Auto-torch management
        if (autoTorch && !torchForcedOn) {
            if (luma < 42f) {
                darkTorchFrames++
                brightTorchFrames = 0
                if (darkTorchFrames >= 5 && !torchOn) {
                    setTorch(true, spokenConfirm = if (introPlaying) null else "Low light. Turning on flashlight.")
                }
            } else if (luma > 110f) {
                brightTorchFrames++
                darkTorchFrames = 0
                if (brightTorchFrames >= 15 && torchOn) {
                    setTorch(false, spokenConfirm = null)
                }
            } else {
                darkTorchFrames = 0
                brightTorchFrames = 0
            }
        }

        // Battery check every 60s
        if (now - lastBatteryCheckMs > 60_000L) {
            lastBatteryCheckMs = now
            val bm = getSystemService(BATTERY_SERVICE) as BatteryManager
            val pct = bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
            val charging = bm.isCharging
            if (pct in 1..15 && !charging && !introPlaying && now - lastBatteryWarnMs > 10 * 60_000L) {
                lastBatteryWarnMs = now
                speaker.alert("Battery low, $pct percent remaining.", false)
            }
        }
    }

    private fun setTorch(on: Boolean, spokenConfirm: String?) {
        val cam = camera ?: return
        if (!cam.cameraInfo.hasFlashUnit()) return
        torchOn = on
        main.post { cam.cameraControl.enableTorch(on) }
        if (!spokenConfirm.isNullOrBlank()) {
            speaker.alert(spokenConfirm, false)
        }
    }

    // ---------------------------------------------------------------- Actions

    fun performAction(action: GestureAction) {
        stopIntroIfPlaying()
        if (practiceMode && action != GestureAction.TOGGLE_PRACTICE && action != GestureAction.HELP) {
            feedback.playTick()
            say(action.practiceHint)
            return
        }
        when (action) {
            GestureAction.DESCRIBE -> {
                feedback.playTick()
                describe()
            }
            GestureAction.READ_TEXT -> {
                feedback.playTick()
                readText()
            }
            GestureAction.LISTEN -> {
                feedback.playTick()
                listen()
            }
            GestureAction.WHO_IS_THIS -> {
                feedback.playTick()
                identifyFaces()
            }
            GestureAction.REMEMBER_FACE -> {
                feedback.playTick()
                startRemember()
            }
            GestureAction.TOGGLE_ALERTS -> {
                feedback.playTick()
                setAlerts(!alertsOn)
            }
            GestureAction.REPEAT_LAST -> {
                feedback.playTick()
                repeatLast()
            }
            GestureAction.HELP -> {
                feedback.playTick()
                startShortIntro()
            }
            GestureAction.TOGGLE_PRACTICE -> {
                feedback.playTick()
                togglePractice()
            }
            GestureAction.SCAN_BARCODE -> {
                feedback.playTick()
                startBarcodeScan()
            }
            GestureAction.IDENTIFY_COLOUR -> {
                feedback.playTick()
                startColourNaming()
            }
            GestureAction.READ_LABEL -> {
                feedback.playTick()
                startLabelRead()
            }
            GestureAction.IDENTIFY_CURRENCY -> {
                feedback.playTick()
                startCurrencyCheck()
            }
            GestureAction.CYCLE_TOOL_NEXT -> {
                feedback.playTick()
                cycleTool(1)
            }
            GestureAction.CYCLE_TOOL_PREV -> {
                feedback.playTick()
                cycleTool(-1)
            }
            GestureAction.RUN_SELECTED_TOOL -> {
                feedback.playTick()
                runSelectedTool()
            }
        }
    }

    fun togglePractice() {
        practiceMode = !practiceMode
        if (practiceMode) {
            say("Gesture practice mode on. Try any gesture to hear what it does. Three-finger tap or say exit practice to leave.")
        } else {
            say("Gesture practice mode off.")
        }
        emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
    }

    fun repeatLast() {
        speaker.repeatLast()
    }

    private fun say(text: String, remember: Boolean = true, onDone: (() -> Unit)? = null) {
        quietUntil = SystemClock.elapsedRealtime() + (text.length * 65L / speaker.speechRate).toLong() + 1000L
        speaker.speak(text, interrupt = true, remember = remember, onDone = onDone)
    }

    fun readText() {
        val frame = latestFrame ?: return say("The camera is not ready yet.") { maybeContinueListening() }
        val luma = latestLuma
        say("Reading text.", remember = false)
        textReader.read(frame, luma) { res ->
            if (res.success) {
                feedback.playSuccess()
                val msg = if (res.guidance != null) "${res.text}. ${res.guidance}" else res.text
                say(msg) { maybeContinueListening() }
            } else {
                feedback.playError()
                say(res.guidance ?: "I could not find any text.") { maybeContinueListening() }
            }
        }
    }

    fun describe(prefix: String = "") {
        if (latestFrame == null) {
            feedback.playError()
            say("The camera is not ready yet.") { maybeContinueListening() }
            return
        }
        val text = prefix + SceneDescriber.describe(latestDets, latestWall)
        feedback.playSuccess()
        say(text) { maybeContinueListening() }
    }

    private fun mergeCustomHazards(existingCustom: List<Detection>, worldStairs: List<Detection>): List<Detection> {
        if (worldStairs.isEmpty()) return existingCustom
        if (existingCustom.isEmpty()) return worldStairs
        val existingStairs = existingCustom.filter { HazardEngine.isStairLabel(it.label) }
        if (existingStairs.isEmpty()) return existingCustom + worldStairs
        val extra = worldStairs.filter { ws ->
            existingStairs.none { es -> Detector.iou(es, ws) > 0.25f }
        }
        return if (extra.isEmpty()) existingCustom else existingCustom + extra
    }

    fun checkCustomHazard(filterLabels: Set<String>) {
        val hd = hazardDetector
        val sd = stairsDetector
        val det = detector
        val clip = clipClassifier
        val wantsStairs = filterLabels.any { HazardEngine.isStairLabel(it) }
        val hdAvailable = hd != null && hd.available
        val sdAvailable = wantsStairs && sd != null
        val worldAvailable = wantsStairs && det != null && det.available
        val clipAvailable = wantsStairs && clip != null
        if (!hdAvailable && !sdAvailable && !worldAvailable && !clipAvailable) {
            feedback.playError()
            say("Hazard detection is unavailable because the hazards model is missing.") { maybeContinueListening() }
            return
        }
        val frame = latestFrame ?: return say(getString(R.string.tool_camera_not_ready)) { maybeContinueListening() }
        hazardExecutor.execute {
            val hdMatches = if (hdAvailable) hd!!.detectSingleFrame(frame, filterLabels) else emptyList()
            val sdMatches = if (sdAvailable) {
                sd!!.detect(frame).map { s ->
                    Detection(
                        label = s.label,
                        score = s.score,
                        x1 = s.box.left.coerceIn(0f, 1f),
                        y1 = s.box.top.coerceIn(0f, 1f),
                        x2 = s.box.right.coerceIn(0f, 1f),
                        y2 = s.box.bottom.coerceIn(0f, 1f)
                    )
                }.filter { it.label in filterLabels }
            } else {
                emptyList()
            }
            val worldMatches = if (worldAvailable) {
                det!!.detect(frame).filter { HazardEngine.isStairLabel(it.label) }
            } else {
                emptyList()
            }
            val clipRes = if (clipAvailable) clip!!.classify(frame) else null
            val clipDirLabel = when {
                clipRes == null -> null
                clipRes.down > clipRes.up * 1.5f -> "stairs_down"
                clipRes.up > clipRes.down * 1.5f -> "stairs_up"
                else -> null
            }
            val rawMatches = mergeCustomHazards(mergeCustomHazards(hdMatches, sdMatches), worldMatches)
            val matches = if (clipDirLabel != null) {
                rawMatches.map { d -> if (d.label == "stairs") d.copy(label = clipDirLabel) else d }
            } else {
                rawMatches
            }
            if (matches.isEmpty()) {
                val clipSaysStairs = clipRes != null && clipRes.stairs >= 0.55f
                if (clipSaysStairs) {
                    val label = clipDirLabel ?: "stairs"
                    val msg = when (label) {
                        "stairs_down" -> "I think there are stairs going down ahead."
                        "stairs_up" -> "I think there are stairs going up ahead."
                        else -> "I think there are stairs ahead."
                    }
                    feedback.playCustomHazardCue(label, "ahead", urgent = label == "stairs_down")
                    say(msg) { maybeContinueListening() }
                } else {
                    feedback.playSuccess()
                    say("I don't see any.") { maybeContinueListening() }
                }
            } else {
                val top = matches.maxByOrNull { it.y2 }!!
                val cx = (top.x1 + top.x2) / 2f
                val zone = if (cx < 0.32f) "left" else if (cx > 0.68f) "right" else "ahead"
                feedback.playCustomHazardCue(top.label, zone, urgent = false)
                say(SceneDescriber.describeCustomQuery(matches)) { maybeContinueListening() }
            }
        }
    }

    // ---------------------------------------------------------------- Everyday Tools

    private fun processActiveToolFrame(frame: Bitmap, now: Long) {
        when (activeTool) {
            ActiveTool.NONE -> Unit
            ActiveTool.BARCODE -> {
                if (now >= toolDeadlineMs) {
                    activeTool = ActiveTool.NONE
                    feedback.playError()
                    say(getString(R.string.barcode_not_found)) { maybeContinueListening() }
                } else if (!toolFrameBusy.getAndSet(true)) {
                    barcodeReader.scanFrame(frame) { result ->
                        toolFrameBusy.set(false)
                        if (activeTool == ActiveTool.BARCODE && result != null) {
                            activeTool = ActiveTool.NONE
                            feedback.playSuccess()
                            say(result) { maybeContinueListening() }
                        }
                    }
                }
            }
            ActiveTool.COLOUR -> {
                if (colourWarmupFrames > 0) {
                    colourWarmupFrames--
                    return
                }
                val sample = ColourNamer.sampleCenter(frame)
                if (colourSamples.isEmpty() && sample.luma < ColourNamer.MIN_LUMA && !colourTorchTried) {
                    colourTorchTried = true
                    if (camera?.cameraInfo?.hasFlashUnit() == true && !torchOn) {
                        setTorch(true, spokenConfirm = null)
                        colourWarmupFrames = 3
                        say(getString(R.string.colour_torch_on), remember = false)
                        return
                    }
                }
                colourSamples.add(sample)
                if (colourSamples.size >= COLOUR_SAMPLE_FRAMES) {
                    activeTool = ActiveTool.NONE
                    val result = ColourNamer.nameColour(this, colourSamples.toList())
                    if (result == getString(R.string.colour_too_dark)) feedback.playError() else feedback.playSuccess()
                    say(result) { maybeContinueListening() }
                }
            }
            ActiveTool.CURRENCY -> {
                if (!toolFrameBusy.getAndSet(true)) {
                    bgExecutor.execute {
                        try {
                            val result = currencySession?.addFrame(frame)
                            if (result != null && activeTool == ActiveTool.CURRENCY) {
                                activeTool = ActiveTool.NONE
                                if (result == getString(R.string.currency_unclear) ||
                                    result == getString(R.string.currency_not_installed)
                                ) {
                                    feedback.playError()
                                } else {
                                    feedback.playSuccess()
                                }
                                say(result) { maybeContinueListening() }
                            }
                        } finally {
                            toolFrameBusy.set(false)
                        }
                    }
                }
            }
        }
    }

    fun startBarcodeScan() {
        if (latestFrame == null) return say(getString(R.string.tool_camera_not_ready)) { maybeContinueListening() }
        activeTool = ActiveTool.BARCODE
        toolDeadlineMs = SystemClock.elapsedRealtime() + BARCODE_TIMEOUT_MS
        toolFrameBusy.set(false)
        say(getString(R.string.barcode_scanning), remember = false)
    }

    fun startColourNaming() {
        if (latestFrame == null) return say(getString(R.string.tool_camera_not_ready)) { maybeContinueListening() }
        colourSamples.clear()
        colourWarmupFrames = 0
        colourTorchTried = false
        activeTool = ActiveTool.COLOUR
        say(getString(R.string.colour_checking), remember = false)
    }

    fun startLabelRead() {
        activeTool = ActiveTool.NONE
        val frame = latestFrame ?: return say(getString(R.string.tool_camera_not_ready)) { maybeContinueListening() }
        say(getString(R.string.label_reading), remember = false)
        labelReader.read(frame, latestLuma) { ok, spoken ->
            if (ok) feedback.playSuccess() else feedback.playError()
            say(spoken) { maybeContinueListening() }
        }
    }

    fun startCurrencyCheck() {
        if (!currencyRecognizer.available) {
            activeTool = ActiveTool.NONE
            feedback.playError()
            say(getString(R.string.currency_not_installed)) { maybeContinueListening() }
            return
        }
        if (latestFrame == null) return say(getString(R.string.tool_camera_not_ready)) { maybeContinueListening() }
        currencySession = CurrencyRecognizer.VoteSession(currencyRecognizer, this)
        toolFrameBusy.set(false)
        activeTool = ActiveTool.CURRENCY
        say(getString(R.string.currency_checking), remember = false)
    }

    private fun cycleTool(delta: Int) {
        val count = TOOL_NAMES.size
        selectedToolIndex = (selectedToolIndex + delta + count) % count
        val toolName = getString(TOOL_NAMES[selectedToolIndex])
        say(getString(R.string.tool_selected, toolName), remember = false)
    }

    private fun runSelectedTool() {
        when (selectedToolIndex) {
            0 -> startBarcodeScan()
            1 -> startColourNaming()
            2 -> startLabelRead()
            3 -> startCurrencyCheck()
        }
    }

    private fun faceModelMissing(): Boolean {
        if (faces.available) return false
        feedback.playError()
        say("Face recognition needs the mobilefacenet model file in the app assets.") { maybeContinueListening() }
        return true
    }

    fun identifyFaces() {
        if (faceModelMissing()) return
        val frame = latestFrame ?: return say("The camera is not ready yet.") { maybeContinueListening() }
        say("Checking faces.", remember = false)
        faces.identify(frame) { results ->
            if (results.isEmpty()) {
                say("I do not see any face.") { maybeContinueListening() }
            } else {
                feedback.playSuccess()
                val msg = results.joinToString(", and ") { r ->
                    val who = r.name ?: "an unknown person"
                    if (r.zone == "ahead") "$who ahead" else "$who on your ${r.zone}"
                }
                say(msg) { maybeContinueListening() }
            }
        }
    }

    fun startRemember() {
        if (faceModelMissing()) return
        awaitingName = true
        say("Point the camera at the face. Say the name after the beep.", remember = false) { listen() }
    }

    private fun rememberFace(name: String) {
        val frame = latestFrame ?: return say("The camera is not ready yet.") { maybeContinueListening() }
        faces.register(
            name,
            frame,
            onFramingOk = { speaker.speak("Face found. Hold still.", interrupt = false, remember = false) }
        ) { res ->
            if (res.success) feedback.playSuccess() else feedback.playError()
            say(res.message) { maybeContinueListening() }
        }
    }

    private fun forgetFace(name: String) {
        val deleted = faces.delete(name)
        if (deleted) feedback.playSuccess() else feedback.playError()
        say(if (deleted) "Forgot $name." else "I do not know anyone called ${name.trim()}.") {
            maybeContinueListening()
        }
    }

    private fun maybeIdentifyFaces(frame: Bitmap, dets: List<Detection>, now: Long) {
        if (!faces.available || now - lastFaceRun < 3000L || faceBusy.get()) return
        if (dets.none { it.label == "person" }) return
        lastFaceRun = now
        faceBusy.set(true)
        faces.identify(frame) { results ->
            faceBusy.set(false)
            val t = SystemClock.elapsedRealtime()
            val fresh = results.filter { it.name != null && t - (faceSpoken[it.name] ?: 0L) > 15_000L }
            if (fresh.isNotEmpty()) {
                fresh.forEach { faceSpoken[it.name!!] = t }
                val firstZone = fresh.first().zone
                feedback.playObstacleCue(firstZone, urgent = false)
                speaker.alert(fresh.joinToString(", ") { r ->
                    if (r.zone == "ahead") "${r.name} ahead" else "${r.name} on your ${r.zone}"
                }, false)
            }
        }
    }

    fun setAlerts(on: Boolean) {
        alertsOn = on
        refreshNotification()
        emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
        say(if (on) "Alerts resumed." else "Alerts paused.") { maybeContinueListening() }
    }

    fun listen() {
        activeTool = ActiveTool.NONE
        main.post {
            speaker.stop()
            lastStatus = "Listening..."
            emitUi(latestDets, latestWallDanger, latestFrame?.width ?: 1, latestFrame?.height ?: 1)
            voice.listen()
        }
    }

    private fun maybeContinueListening() {
        if (continuousListening && !awaitingName) {
            main.postDelayed({ if (continuousListening && !voice.listening) listen() }, 250L)
        }
    }

    private fun handleCommand(raw: String) {
        if (awaitingName) {
            awaitingName = false
            rememberFace(CommandParser.titleCase(raw))
            return
        }
        when (val intent = CommandParser.parse(raw)) {
            VoiceIntent.Describe -> describe()
            VoiceIntent.ReadText -> readText()
            VoiceIntent.WhoIsThis -> identifyFaces()
            VoiceIntent.StartRememberFace -> startRemember()
            is VoiceIntent.RememberFaceAs -> if (!faceModelMissing()) rememberFace(intent.name)
            is VoiceIntent.ForgetFace -> forgetFace(intent.name)
            VoiceIntent.PauseAlerts -> setAlerts(false)
            VoiceIntent.ResumeAlerts -> setAlerts(true)
            VoiceIntent.RepeatLast -> repeatLast()
            VoiceIntent.SpeakFaster -> {
                val r = speaker.adjustRate(0.2f)
                feedback.playSuccess()
                say("Speaking faster, ${"%.1f".format(r)} speed.") { maybeContinueListening() }
            }
            VoiceIntent.SpeakSlower -> {
                val r = speaker.adjustRate(-0.2f)
                feedback.playSuccess()
                say("Speaking slower, ${"%.1f".format(r)} speed.") { maybeContinueListening() }
            }
            VoiceIntent.NormalSpeed -> {
                speaker.resetRate()
                feedback.playSuccess()
                say("Normal speech speed restored.") { maybeContinueListening() }
            }
            VoiceIntent.TorchOn -> {
                autoTorch = false
                torchForcedOn = true
                setTorch(true, null)
                feedback.playSuccess()
                say("Flashlight on.") { maybeContinueListening() }
            }
            VoiceIntent.TorchOff -> {
                autoTorch = false
                torchForcedOn = false
                setTorch(false, null)
                feedback.playSuccess()
                say("Flashlight off.") { maybeContinueListening() }
            }
            VoiceIntent.TorchAuto -> {
                autoTorch = true
                torchForcedOn = false
                feedback.playSuccess()
                say("Automatic flashlight enabled.") { maybeContinueListening() }
            }
            VoiceIntent.StartPractice -> {
                if (!practiceMode) togglePractice()
            }
            VoiceIntent.StopPractice -> {
                if (practiceMode) togglePractice()
            }
            VoiceIntent.StartContinuous -> {
                continuousListening = true
                feedback.playSuccess()
                say("Continuous listening on. Say stop listening to turn it off.") { maybeContinueListening() }
            }
            VoiceIntent.StopContinuous -> {
                continuousListening = false
                voice.stop()
                feedback.playSuccess()
                say("Continuous listening off.")
            }
            VoiceIntent.SkipIntro -> {
                val wasPlaying = stopIntroIfPlaying()
                feedback.playSuccess()
                say(if (wasPlaying) "Intro skipped." else "No intro is playing.") { maybeContinueListening() }
            }
            VoiceIntent.ShortIntroOff -> {
                getSharedPreferences("vision_prefs", Context.MODE_PRIVATE)
                    .edit().putBoolean(KEY_SHORT_INTRO, false).apply()
                stopIntroIfPlaying()
                feedback.playSuccess()
                say("Short intro turned off.") { maybeContinueListening() }
            }
            VoiceIntent.ShortIntroOn -> {
                getSharedPreferences("vision_prefs", Context.MODE_PRIVATE)
                    .edit().putBoolean(KEY_SHORT_INTRO, true).apply()
                feedback.playSuccess()
                say("Short intro turned on.") { maybeContinueListening() }
            }
            VoiceIntent.CheckStairs -> checkCustomHazard(setOf("stairs", "stairs_up", "stairs_down"))
            VoiceIntent.CheckCurb -> checkCustomHazard(setOf("curb"))
            VoiceIntent.CheckHole -> checkCustomHazard(setOf("pothole"))
            VoiceIntent.ScanBarcode -> { feedback.playTick(); startBarcodeScan() }
            VoiceIntent.IdentifyColour -> { feedback.playTick(); startColourNaming() }
            VoiceIntent.ReadLabel -> { feedback.playTick(); startLabelRead() }
            VoiceIntent.IdentifyCurrency -> { feedback.playTick(); startCurrencyCheck() }
            VoiceIntent.Help -> say(HELP_TEXT) { maybeContinueListening() }
            VoiceIntent.Unknown -> {
                feedback.playError()
                say("I didn't catch that. Say help for commands.") { maybeContinueListening() }
            }
        }
    }

    override fun onDestroy() {
        lifecycleRegistry.currentState = Lifecycle.State.DESTROYED
        onUiUpdate = null
        motion?.stop()
        mediaButtons?.release()
        wakeLock?.let { if (it.isHeld) it.release() }
        clipClosing.set(true)
        if (::analysisExecutor.isInitialized) analysisExecutor.shutdown()
        if (::hazardExecutor.isInitialized) hazardExecutor.shutdown()
        if (::clipExecutor.isInitialized) {
            clipExecutor.execute {
                clipClassifier?.close()
                clipClassifier = null
            }
            clipExecutor.shutdown()
        }
        if (::bgExecutor.isInitialized) bgExecutor.shutdown()
        detector?.close()
        hazardDetector?.close()
        stairsDetector?.close()
        if (::barcodeReader.isInitialized) barcodeReader.close()
        if (::currencyRecognizer.isInitialized) currencyRecognizer.close()
        if (::voice.isInitialized) voice.destroy()
        if (::feedback.isInitialized) feedback.shutdown()
        if (::speaker.isInitialized) speaker.shutdown()
        super.onDestroy()
    }

    companion object {
        private const val CHANNEL_ID = "vision_assistant_channel"
        private const val NOTIFICATION_ID = 1001
        private const val KEY_ONBOARDING_DONE = "onboarding_done"
        private const val KEY_SHORT_INTRO = "short_intro_enabled"
        private const val BARCODE_TIMEOUT_MS = 8000L
        private const val COLOUR_SAMPLE_FRAMES = 4
        private val TOOL_NAMES = listOf(
            R.string.tool_name_barcode,
            R.string.tool_name_colour,
            R.string.tool_name_label,
            R.string.tool_name_currency
        )

        private val SHORT_INTRO_STEPS = listOf(
            IntroStep(0, 9, "Vision Assistant ready.", IntroAnim.READY),
            IntroStep(1, 9, "Tap once to describe what is around you.", IntroAnim.TAP),
            IntroStep(2, 9, "Double tap to read text.", IntroAnim.DOUBLE_TAP),
            IntroStep(3, 9, "Press and hold, then speak a command.", IntroAnim.LONG_PRESS),
            IntroStep(4, 9, "Swipe right to hear who is in front of you.", IntroAnim.SWIPE_RIGHT),
            IntroStep(5, 9, "Swipe left to remember a face.", IntroAnim.SWIPE_LEFT),
            IntroStep(6, 9, "Swipe up or down to pause or resume alerts.", IntroAnim.SWIPE_VERTICAL),
            IntroStep(7, 9, "Tap with two fingers to repeat the last message.", IntroAnim.TWO_FINGER_TAP),
            IntroStep(8, 9, "Tap with three fingers to hear these instructions again.", IntroAnim.THREE_FINGER_TAP)
        )

        const val ACTION_TOGGLE_ALERTS = "com.visionassistant.app.ACTION_TOGGLE_ALERTS"
        const val ACTION_STOP_SERVICE = "com.visionassistant.app.ACTION_STOP_SERVICE"

        const val READY_LINE =
            "Vision Assistant ready. Long press anywhere to speak a command, or say help."

        const val GESTURE_GUIDE =
            "Single tap anywhere to describe what's ahead. Double tap to read text. " +
                "Long press to speak a command. Swipe right for who is this, swipe left to remember a face, " +
                "swipe up or down to pause alerts, two-finger tap to repeat, and three-finger tap anytime for help. " +
                "Hazard detection is a help only. Keep using your cane or guide dog."

        const val HELP_TEXT =
            "$GESTURE_GUIDE You can also press volume down to speak, volume up to describe, " +
                "or shake the phone for an emergency check. Voice commands include: describe, read text, " +
                "scan barcode, what colour, read label, read currency, " +
                "are there stairs, any steps, is there a kerb, is there a hole, who is this, remember face, forget a name, pause or resume alerts, " +
                "speak faster or slower, flashlight on or off, continuous listening, and practice gestures."
    }
}
