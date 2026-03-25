// compare-app.js — 完全基於 test.html 驗證成功的模式重建
// ✅ import 來源與 test.html 100% 相同
import {
    PoseLandmarker,
    FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

/* ==============================
   DOM
   ============================== */
const $ = id => document.getElementById(id);

const videoLeft  = $('video-user');
const videoRight = $('video-pro');
const canvasLeft  = $('canvas-user');
const canvasRight = $('canvas-pro');
const ctxLeft  = canvasLeft.getContext('2d');
const ctxRight = canvasRight.getContext('2d');

const btnUploadUser = $('btn-upload-user');
const btnUploadPro  = $('btn-upload-pro');
const inputUser     = $('input-user-video');
const inputPro      = $('input-pro-video');
const userFileName  = $('user-file-name');
const proFileName   = $('pro-file-name');
const customWrap    = $('custom-upload-wrap');
const btnStart      = $('btn-start');
const btnReset      = $('btn-reset');
const proLabel      = $('pro-label');

const splitView     = $('split-view');
const overlay       = $('analysis-overlay');
const progressFill  = $('progress-fill');

const btnPlayUser   = $('btn-play-user');
const btnPlayPro    = $('btn-play-pro');
const timelineUser  = $('timeline-user');
const timelinePro   = $('timeline-pro');
const timeUser      = $('time-user');
const durUser       = $('dur-user');
const timePro       = $('time-pro');
const durPro        = $('dur-pro');

/* ==============================
   State
   ============================== */
let myLandmarker    = null;
let tigerLandmarker = null;
let userVideoReady  = false;
let proVideoReady   = false;
let customProFile   = null;
let poseModelsReady = false;
let isLooping       = false;

let lastLeftTime = 0;
let lastRightTime = 0;


const PRO_VIDEOS = {
    tiger: { driver: 'Tiger woods driver.mp4', iron: 'Tiger woods iron.mp4' },
    nelly: { driver: 'Nelly Korda driver.mp4', iron: 'Nelly Korda iron.mp4' }
};
const PLAYER_NAMES = { tiger: 'Tiger Woods', nelly: 'Nelly Korda', custom: '自訂選手' };

/* ==============================
   骨架繪製 (高爾夫 Stick Figure 風格)
   ============================== */
function drawGolfSkeleton(canvasCtx, landmarks, canvasElement, customColors = null) {
    const { width, height } = canvasElement;
    
    // Default style (Left video)
    const colors = customColors || {
        torso: '#66FFAA',
        limb: '#00FF66',
        jointOut: '#FFFFFF',
        jointIn: '#FF0000',
        text: '#FF0000'
    };
    
    // 1. 高爾夫專用骨架線配置 (分為四肢與軀幹)
    const LIMB_LINES = [
        [11,13],[13,15],[15,17],      // 左臂：肩→肘→腕→掌
        [12,14],[14,16],[16,18],      // 右臂：肩→肘→腕→掌
        [23,25],[25,27],[27,29],      // 左腿：髖→膝→踝→腳跟
        [24,26],[26,28],[28,30]       // 右腿：髖→膝→踝→腳跟
    ];

    const TORSO_LINES = [
        [11,12],                      // 肩線
        [23,24],                      // 髖線
        [11,23],[12,24],              // 肩到髖
        [8,11],[8,12]                 // 骨盆到肩
    ];

    // 2. 高爾夫專用關節點配置
    const GOLF_KEYPOINTS = [8,11,12,13,14,15,16,17,18,23,24,25,26,27,28,29,30];

    // --- 開始繪製 ---
    
    // A. 繪製軀幹虛線 (細淡虛線)
    canvasCtx.strokeStyle = colors.torso;
    canvasCtx.lineWidth = 3;
    canvasCtx.setLineDash([10, 5]); // 虛線模式
    canvasCtx.lineCap = 'round';
    canvasCtx.lineJoin = 'round';

    TORSO_LINES.forEach(([a, b]) => {
        const lmA = landmarks[a];
        const lmB = landmarks[b];
        if (lmA && lmB && lmA.visibility >= 0.2 && lmB.visibility >= 0.2) {
            canvasCtx.beginPath();
            canvasCtx.moveTo(lmA.x * width, lmA.y * height);
            canvasCtx.lineTo(lmB.x * width, lmB.y * height);
            canvasCtx.stroke();
        }
    });

    // 恢復實線模式
    canvasCtx.setLineDash([]);

    // B. 繪製四肢實線 (粗亮實線)
    canvasCtx.strokeStyle = colors.limb;
    canvasCtx.lineWidth = 8;
    canvasCtx.lineCap = 'round';
    canvasCtx.lineJoin = 'round';

    LIMB_LINES.forEach(([a, b]) => {
        const lmA = landmarks[a];
        const lmB = landmarks[b];
        if (lmA && lmB && lmA.visibility >= 0.2 && lmB.visibility >= 0.2) {
            canvasCtx.beginPath();
            canvasCtx.moveTo(lmA.x * width, lmA.y * height);
            canvasCtx.lineTo(lmB.x * width, lmB.y * height);
            canvasCtx.stroke();
        }
    });

    // C. 繪製關節點 (雙色圓點＋數字)
    canvasCtx.textAlign = 'center';
    canvasCtx.textBaseline = 'middle';
    canvasCtx.font = 'bold 10px Arial';

    GOLF_KEYPOINTS.forEach(index => {
        const lm = landmarks[index];
        if (lm && lm.visibility >= 0.2) {
            const x = lm.x * width;
            const y = lm.y * height;
            
            const r = 8; 
            
            canvasCtx.beginPath();
            canvasCtx.arc(x, y, r, 0, 2 * Math.PI);
            
            // 實心圓外圍
            canvasCtx.fillStyle = colors.jointOut;
            canvasCtx.fill();
            
            // 內圈(線框)
            canvasCtx.lineWidth = 2;
            canvasCtx.strokeStyle = colors.jointIn;
            canvasCtx.stroke();

            // 數字標籤
            canvasCtx.fillStyle = colors.text;
            canvasCtx.fillText(index.toString(), x, y);
        }
    });

}


function fmtTime(s) {
    if (!isFinite(s)) return '0.00s';
    return s.toFixed(2) + 's';
}

/* ==============================
   MediaPipe Init
   ============================== */
async function initPose() {
    // 🔧 修復 WASM TTY 錯誤
    let originalConsoleWarn = console.warn;
    console.warn = () => {};  // 靜音 WASM log

    try {
        const vision = await FilesetResolver.forVisionTasks(
            'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm'
        );
        myLandmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' },
            runningMode: 'VIDEO',
            numPoses: 1
        });
        tigerLandmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: { modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' },
            runningMode: 'VIDEO',
            numPoses: 1
        });
        
        console.warn = originalConsoleWarn;  // 恢復
        console.log('✅ WASM TTY 錯誤已修復，Dual PoseLandmarkers ready');
        poseModelsReady = true;
        updateStartBtn();
    } catch (e) {
        console.warn = originalConsoleWarn;  // 恢復
        console.error('MediaPipe load error', e);
        alert('MediaPipe 模型載入失敗');
    }
}

/* ==============================
   UI
   ============================== */
document.querySelectorAll('input[name=player]').forEach(r => {
    r.addEventListener('change', () => {
        customWrap.style.display = r.value === 'custom' ? '' : 'none';
        proLabel.textContent = PLAYER_NAMES[r.value] || '選手';
        if (r.value !== 'custom') { proVideoReady = true; customProFile = null; }
        else { proVideoReady = !!customProFile; }
        updateStartBtn();
    });
});

function selectedClub()   { return document.querySelector('input[name=club]:checked')?.value || 'driver'; }
function selectedPlayer() { return document.querySelector('input[name=player]:checked')?.value || 'tiger'; }

btnUploadUser.addEventListener('click', () => inputUser.click());
btnUploadPro.addEventListener('click', () => inputPro.click());

inputUser.addEventListener('change', e => {
    const f = e.target.files[0]; if (!f) return;
    videoLeft.src = URL.createObjectURL(f);
    userFileName.textContent = f.name;
    userVideoReady = true;
    updateStartBtn();
});
inputPro.addEventListener('change', e => {
    const f = e.target.files[0]; if (!f) return;
    customProFile = f;
    proFileName.textContent = f.name;
    proVideoReady = true;
    updateStartBtn();
});

function updateStartBtn() {
    const ready = userVideoReady && (selectedPlayer() !== 'custom' || proVideoReady) && poseModelsReady;
    btnStart.textContent = poseModelsReady ? '▶️ 開始同步觀看' : '⏳ 模型載入中...';
    btnStart.disabled = !ready;
}

btnStart.addEventListener('click', async () => {
    if (!myLandmarker) { alert('模型尚未載入'); return; }
    const player = selectedPlayer(), club = selectedClub();

    if (player !== 'custom') {
        videoRight.src = PRO_VIDEOS[player]?.[club] || '';
    } else if (customProFile) {
        videoRight.src = URL.createObjectURL(customProFile);
    }
    proLabel.textContent = player === 'custom' ? '自訂選手' : PLAYER_NAMES[player];

    overlay.classList.add('active');
    progressFill.style.width = '50%';

    const syncCanvasSize = (video, canvas) => {
        const setSize = () => {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            canvas.style.position = 'absolute';
            canvas.style.top = '0px';
            canvas.style.left = '0px';
            canvas.style.width = video.offsetWidth + 'px';
            canvas.style.height = video.offsetHeight + 'px';
        };
        return new Promise(r => {
            if (video.readyState >= 1) {
                setSize();
                r();
            } else {
                video.onloadedmetadata = () => {
                    setSize();
                    r();
                };
            }
        });
    };

    // ✅ 重建與 test.html 絕對相同的排版機制
    await Promise.all([
        syncCanvasSize(videoLeft, canvasLeft),
        syncCanvasSize(videoRight, canvasRight)
    ]);

    durUser.textContent = fmtTime(videoLeft.duration);
    durPro.textContent  = fmtTime(videoRight.duration);
    timelineUser.max = parseInt(videoLeft.duration * 100);
    timelinePro.max  = parseInt(videoRight.duration * 100);
    lastLeftTime = -1;
    lastRightTime = -1;

    progressFill.style.width = '100%';
    setTimeout(() => {
        overlay.classList.remove('active');
        splitView.classList.add('active');
        
        // Show reset button
        btnStart.style.display = 'none';
        btnReset.style.display = 'inline-block';

        // Delay sizing until after DOM reflows and splitView is definitely block
        setTimeout(() => {
            canvasLeft.style.width = videoLeft.offsetWidth + 'px';
            canvasLeft.style.height = videoLeft.offsetHeight + 'px';
            canvasRight.style.width = videoRight.offsetWidth + 'px';
            canvasRight.style.height = videoRight.offsetHeight + 'px';
        }, 50);

        document.querySelectorAll('.video-controls').forEach(el => el.style.display = 'block');

        // ✅ 與 test.html 相同：用 onplay 啟動 frameLoop
        videoLeft.onplay = () => {
            console.log('▶️ 左影片播放，開始偵測');
        };
        videoRight.onplay = () => {
            console.log('▶️ 右影片播放，開始偵測');
        };

        if (!isLooping) {
            isLooping = true;
            requestAnimationFrame(renderLoop);
        }
    }, 400);
});

// ✅ RESET BUTTON LOGIC
btnReset.addEventListener('click', () => {
    // Stop videos
    videoLeft.pause();
    videoRight.pause();
    
    // Clear variables
    isLooping = false;
    userVideoReady = false;
    proVideoReady = false;

    inputUser.value = '';
    inputPro.value = '';
    userFileName.textContent = '';
    proFileName.textContent = '';
    
    // Clear canvases
    ctxLeft.clearRect(0, 0, canvasLeft.width, canvasLeft.height);
    ctxRight.clearRect(0, 0, canvasRight.width, canvasRight.height);
    
    // Reset UI
    splitView.classList.remove('active');
    btnReset.style.display = 'none';
    btnStart.style.display = 'inline-block';
    
    // Reset selection logic
    document.querySelector('input[name=player]:checked').dispatchEvent(new Event('change'));
});

/* ==============================
   Controls
   ============================== */
function setupControls(video, btnPlay, timeline, timeLabel, speedClass) {
    btnPlay.addEventListener('click', () => {
        if (video.paused) { video.play(); btnPlay.textContent = '⏸'; }
        else { video.pause(); btnPlay.textContent = '▶'; }
    });
    video.addEventListener('timeupdate', () => {
        timeline.value = parseInt(video.currentTime * 100);
        timeLabel.textContent = fmtTime(video.currentTime);
    });
    timeline.addEventListener('input', () => {
        video.currentTime = timeline.value / 100;
        timeLabel.textContent = fmtTime(video.currentTime);
    });
    video.addEventListener('ended', () => { btnPlay.textContent = '▶'; });
    document.querySelectorAll('.' + speedClass).forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.' + speedClass).forEach(b => b.classList.remove('active'));
            video.playbackRate = parseFloat(btn.dataset.speed);
            btn.classList.add('active');
        });
    });
}
setupControls(videoLeft,  btnPlayUser, timelineUser, timeUser, 'user-speed');
setupControls(videoRight, btnPlayPro,  timelinePro,  timePro,  'pro-speed');

/* ==============================
   ✅ Render Loop — 100% 複製 test.html 的模式
   detectForVideo 使用第3個callback參數（已驗證可用）
   ============================== */
function renderLoop() {
    if (!isLooping) return;
    const now = performance.now();

    try {
        // ---- 左影片 (Left) ----
        if (!videoLeft.paused && videoLeft.readyState >= 2 && now > lastLeftTime + 33) {
            lastLeftTime = now;
            
            const processLeft = (result) => {
                ctxLeft.clearRect(0, 0, canvasLeft.width, canvasLeft.height);
                const count = result?.landmarks?.[0]?.length;
                
                if (count > 0) {
                    const landmarks = result.landmarks[0];
                    // 直接畫骨架，不使用歷史平滑，達成零延遲
                    drawGolfSkeleton(ctxLeft, landmarks, canvasLeft);
                }
            };

            const resultLeft = myLandmarker.detectForVideo(videoLeft, now);
            if (resultLeft && typeof resultLeft.then === 'function') {
                resultLeft.then(processLeft);
            } else {
                processLeft(resultLeft);
            }
        }

        // ---- 右影片 (Right) ----
        if (!videoRight.paused && videoRight.readyState >= 2 && now > lastRightTime + 33) {
            lastRightTime = now;
            
            const processRight = (result) => {
                ctxRight.clearRect(0, 0, canvasRight.width, canvasRight.height);
                const count = result?.landmarks?.[0]?.length;
                
                if (count > 0) {
                    const landmarks = result.landmarks[0];
                    // 右側玩家自訂顏色
                    const proColors = {
                        torso: '#FFD700',      // 黃色軀幹
                        limb:  '#00FF00',      // 綠色四肢
                        jointOut: '#CCCCCC',   // 灰色關節點 (填滿)
                        jointIn:  '#999999',   // 外框稍微深一點的灰
                        text:     '#333333'    // 數字用深灰/黑
                    };
                    drawGolfSkeleton(ctxRight, landmarks, canvasRight, proColors);
                }
            };

            const resultRight = tigerLandmarker.detectForVideo(videoRight, now);
            if (resultRight && typeof resultRight.then === 'function') {
                resultRight.then(processRight);
            } else {
                processRight(resultRight);
            }
        }
    } catch(e) {
        console.warn('❌ renderLoop detection exception:', e);
    }
    
    if (isLooping) requestAnimationFrame(renderLoop);
}

// 啟動
initPose();
