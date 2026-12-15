/* ===== Face Registration — Guided 5-step flow ===== */

const video      = document.getElementById("camera");
const captureBtn = document.getElementById("capture-btn");
const canvas     = document.createElement("canvas");
const userId     = document.getElementById("user-id").value;

/* POST endpoint có thể được override qua data attribute — cho phép trang kiosk
 * dùng endpoint riêng không cần admin_required.
 * Fallback: /users/face-register/<id> (admin trong web app) */
const postUrlEl  = document.getElementById("face-post-url");
const postUrl    = postUrlEl ? postUrlEl.value : ("/users/face-register/" + userId);
/* URL redirect sau khi bấm "Hoàn tất" — trang kiosk đi tiếp sang success */
const doneUrlEl  = document.getElementById("face-done-url");
const doneUrl    = doneUrlEl ? doneUrlEl.value : null;

/* Endpoint Pi Camera. Trang admin dùng mặc định dưới /users (cần đăng nhập).
 * Trang kiosk ghi đè bằng các input ẩn để dùng endpoint /kiosk (chỉ localhost). */
function hiddenValue(id, fallback) {
    const el = document.getElementById(id);
    return el ? el.value : fallback;
}
const piStatusUrl  = hiddenValue("pi-status-url",  "/users/pi-camera-status");
const piStreamUrl  = hiddenValue("pi-stream-url",  "/users/pi-camera-stream");
const piCaptureUrl = hiddenValue("pi-capture-url", "/users/face-capture-pi/" + userId);

/* ---------- DOM refs ---------- */
const stepNumber      = document.getElementById("step-number");
const stepText        = document.getElementById("step-text");
const stepBadge       = document.getElementById("step-badge");
const directionArrow  = document.getElementById("direction-arrow");
const oval            = document.getElementById("oval");
const statusBox       = document.getElementById("status");
const countdownEl     = document.getElementById("countdown-overlay");
const skipBtn         = document.getElementById("skip-btn");
const controlSection  = document.getElementById("control-section");
const completeSection = document.getElementById("complete-section");
const dots            = document.querySelectorAll(".progress-dots .dot");

/* ---------- 5 registration steps ---------- */
const STEPS = [
    { text: "Nhìn thẳng vào camera",    arrow: "",  cls: "" },
    { text: "Quay mặt sang TRÁI",       arrow: "←", cls: "arrow-left"  },
    { text: "Quay mặt sang PHẢI",       arrow: "→", cls: "arrow-right" },
    { text: "Ngửa mặt lên nhẹ",         arrow: "↑", cls: "arrow-up"    },
    { text: "Cúi mặt xuống nhẹ",        arrow: "↓", cls: "arrow-down"  },
];

let currentStep    = 0;
let completedSteps = 0;
let isProcessing   = false;

/* ===================================================
   Camera — Auto-detect Pi Camera vs browser webcam
   =================================================== */
let usePiCamera = false;

async function startCamera() {
    // Check nếu backend có Pi Camera đang chạy
    try {
        const resp = await fetch(piStatusUrl);
        const data = await resp.json();
        usePiCamera = data.available === true;
    } catch (e) {
        usePiCamera = false;
    }

    if (usePiCamera) {
        // Thay <video> bằng <img> nhận MJPEG stream (1 kết nối, ~10 FPS)
        const wrapper = video.parentNode;
        const img = document.createElement("img");
        img.id = "camera-img";
        img.style.cssText = "width: 100%; display: block;";
        img.src = piStreamUrl;

        video.style.display = "none";
        wrapper.insertBefore(img, video);
        captureBtn.disabled = false;
        showStep(0);
        return;
    }

    // Fallback: webcam browser. Trình duyệt chỉ cho mở webcam trên https hoặc
    // localhost; mở web admin qua http://100.x.x.x thì không có getUserMedia.
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        statusBox.className = "alert alert-warning";
        statusBox.textContent = "Camera Pi chưa sẵn sàng và trình duyệt không cho mở webcam qua http. "
            + "Kiểm tra camera ở trang Trạng thái, hoặc đăng ký tại kiosk.";
        return;
    }
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 480, facingMode: "user" }
        });
        video.srcObject = stream;
        captureBtn.disabled = false;
        showStep(0);
    } catch (e) {
        statusBox.className = "alert alert-danger";
        statusBox.textContent = "Không mở được camera. Hãy cấp quyền truy cập camera.";
        console.error(e);
    }
}

/* ===================================================
   Step display
   =================================================== */
function showStep(index) {
    if (index >= STEPS.length) { showComplete(); return; }

    currentStep = index;
    var step = STEPS[index];

    /* instruction card */
    stepNumber.textContent = "Bước " + (index + 1) + " / " + STEPS.length;
    stepText.textContent   = step.text;
    stepBadge.textContent  = (index + 1) + "/" + STEPS.length;

    /* direction arrow */
    if (step.arrow) {
        directionArrow.textContent = step.arrow;
        directionArrow.className   = step.cls;
        directionArrow.style.display = "block";
    } else {
        directionArrow.style.display = "none";
    }

    /* oval reset */
    oval.className = "";

    /* progress dots */
    for (var i = 0; i < dots.length; i++) {
        dots[i].className = "dot";
        if (i < index && i < completedSteps) dots[i].classList.add("done");
        /* dots of skipped steps stay grey */
    }
    /* mark all actually-completed dots */
    updateDots();
    dots[index].classList.add("active");

    /* buttons */
    captureBtn.disabled = false;
    setCaptureLabel("Chụp", '<i class="bi bi-camera"></i> Chụp');

    /* skip button — hidden for step 1 (front face is mandatory) */
    skipBtn.style.display = (index === 0) ? "none" : "block";

    /* hint */
    if (index === 0) {
        statusBox.className = "alert alert-info";
        statusBox.textContent = "Đặt khuôn mặt vào giữa khung tròn, đảm bảo đủ ánh sáng.";
    } else {
        statusBox.className = "alert alert-info";
        statusBox.textContent = step.text + " rồi nhấn Chụp.";
    }
}

/* keep dots in sync with completedSteps array */
var completedSet = [];          /* indices that were actually captured */

function updateDots() {
    for (var i = 0; i < dots.length; i++) {
        dots[i].className = "dot";
        if (completedSet.indexOf(i) !== -1) dots[i].classList.add("done");
    }
}

/* ===================================================
   Countdown 3-2-1
   =================================================== */
function countdown() {
    return new Promise(function (resolve) {
        captureBtn.disabled = true;
        skipBtn.style.display = "none";
        countdownEl.style.display = "block";

        var count = 3;
        function tick() {
            countdownEl.textContent = count;
            countdownEl.className   = "";
            /* force reflow to re-trigger animation */
            void countdownEl.offsetWidth;
            countdownEl.className = "pop";

            if (count <= 0) {
                countdownEl.style.display = "none";
                resolve();
                return;
            }
            count--;
            setTimeout(tick, 700);
        }
        tick();
    });
}

/* ===================================================
   Capture & send to server
   =================================================== */
async function captureStep() {
    if (isProcessing) return;
    isProcessing = true;

    /* countdown */
    await countdown();

    /* visual: scanning */
    oval.className = "scanning";
    statusBox.className   = "alert alert-info";
    statusBox.textContent = "Đang xử lý...";

    try {
        var resp;
        if (usePiCamera) {
            // Chụp từ Pi Camera qua backend
            resp = await fetch(piCaptureUrl, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({})
            });
        } else {
            // Chụp từ webcam browser
            canvas.width  = video.videoWidth;
            canvas.height = video.videoHeight;
            canvas.getContext("2d").drawImage(video, 0, 0);
            var imageData = canvas.toDataURL("image/jpeg", 0.9);
            resp = await fetch(postUrl, {
                method:  "POST",
                headers: { "Content-Type": "application/json" },
                body:    JSON.stringify({ image: imageData })
            });
        }
        var result = await resp.json();

        if (result.success) {
            /* success feedback */
            oval.className = "success";
            statusBox.className   = "alert alert-success";
            statusBox.textContent = result.message;

            /* update face count badge */
            var badge = document.getElementById("face-count");
            if (badge && result.face_count !== undefined) {
                badge.textContent = result.face_count;
            }

            completedSteps++;
            completedSet.push(currentStep);
            updateDots();

            /* auto-advance after brief pause */
            await sleep(1000);
            showStep(currentStep + 1);
        } else {
            /* failure — let user retry this step */
            oval.className = "fail";
            statusBox.className   = "alert alert-danger";
            statusBox.textContent = result.message + " Thử lại.";
            captureBtn.disabled   = false;
            setCaptureLabel("Thử lại", '<i class="bi bi-arrow-repeat"></i> Thử lại');
            if (currentStep > 0) skipBtn.style.display = "block";
        }
    } catch (e) {
        oval.className = "fail";
        statusBox.className   = "alert alert-danger";
        statusBox.textContent = "Lỗi kết nối server.";
        captureBtn.disabled   = false;
        if (currentStep > 0) skipBtn.style.display = "block";
        console.error(e);
    }

    isProcessing = false;
}

/* ===================================================
   Skip / Complete / More
   =================================================== */
function skipStep() {
    if (isProcessing) return;
    showStep(currentStep + 1);
}

function showComplete() {
    controlSection.style.display  = "none";
    completeSection.style.display = "block";
    directionArrow.style.display  = "none";
    oval.className   = "success";
    stepBadge.textContent = "✓";

    statusBox.className   = "alert alert-success";
    statusBox.textContent = "Hoàn tất đăng ký khuôn mặt! (Đã chụp " + completedSteps + "/" + STEPS.length + " góc)";

    /* Nếu có doneUrl (kiosk flow) — auto redirect sau 2s */
    if (doneUrl) {
        setTimeout(function () { window.location.href = doneUrl; }, 2000);
    }
}

function captureMore() {
    completeSection.style.display = "none";
    controlSection.style.display  = "block";
    currentStep    = 0;
    completedSteps = 0;
    completedSet   = [];
    showStep(0);
}

/* ===================================================
   Helpers
   =================================================== */
/* Trang kiosk có icon SVG sẵn trong nút và bọc chữ trong .btn-label: chỉ đổi
 * chữ, giữ icon. Trang admin (Bootstrap Icons) thì thay cả nội dung. */
function setCaptureLabel(text, html) {
    const label = captureBtn.querySelector(".btn-label");
    if (label) label.textContent = text;
    else captureBtn.innerHTML = html;
}

function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

/* ===================================================
   Init
   =================================================== */
captureBtn.addEventListener("click", captureStep);
startCamera();
