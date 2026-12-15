/* ===== Kiosk: tự nhận diện khuôn mặt để mở ngăn =====
 *
 * Hai chế độ, server chọn sẵn qua data-backend của #kioskFace:
 *   backend = "1": trang đang mở trên màn hình của Pi. Xem trước bằng MJPEG
 *                  từ Pi Camera, nhận diện bằng POST /kiosk/api/recognize-camera
 *                  (server tự lấy khung hình mới nhất).
 *   backend = "0": trang mở từ PC/laptop. Dùng webcam của trình duyệt
 *                  (getUserMedia), gửi ảnh lên /kiosk/api/recognize.
 *
 * Khi khớp người, server đã nhớ kết quả trong session. Trang chỉ cần gửi
 * form xác nhận (không kèm user_id).
 */
(function () {
    const root = document.getElementById("kioskFace");
    if (!root) return;

    const backend = root.dataset.backend === "1";
    const preview = document.getElementById("preview");
    const status = document.getElementById("scanStatus");
    const form = document.getElementById("autoVerifyForm");
    const canvas = document.createElement("canvas");

    // Khoảng cách giữa 2 lần quét. Cờ busy chặn chồng lấn nên nếu Pi xử lý
    // chậm hơn khoảng này thì lần quét sau tự chờ lần trước xong, không dồn ứ.
    // Một lượt nhận diện trên Pi mất khoảng 0,1-0,15 giây.
    const SCAN_MS = 300;
    // Không ai dùng thì kiosk_base.html tự về trang chủ + màn hình chờ sau
    // 60 giây (data-idle), camera và CPU được nghỉ. Trang này không tự đếm.

    // Báo "không xác thực được" chỉ giữ ngần này rồi chuyển sang "đang nhận
    // diện lại", để người dùng thấy máy vẫn đang thử chứ không đứng yên.
    const SPOOF_MSG_MS = 1000;

    let done = false;
    let busy = false;
    let timer = null;
    let spoofShownAt = 0;

    function setStatus(text, kind) {
        status.textContent = text;
        status.dataset.kind = kind || "";
    }

    function showSpoof(message) {
        const now = Date.now();
        if (!spoofShownAt) {
            spoofShownAt = now;
            setStatus(message, "warn");
        } else if (now - spoofShownAt >= SPOOF_MSG_MS) {
            setStatus("Đang nhận diện lại… Nhìn thẳng vào camera "
                      + "hoặc dùng mật khẩu.", "warn");
        }
    }

    function stopCamera() {
        if (backend) {
            preview.removeAttribute("src");   // đóng kết nối MJPEG
        } else if (preview.srcObject) {
            preview.srcObject.getTracks().forEach(t => t.stop());
            preview.srcObject = null;
        }
    }

    async function requestRecognition() {
        if (backend) {
            return fetch(root.dataset.cameraUrl, { method: "POST" });
        }
        if (!preview.videoWidth) return null;
        canvas.width = preview.videoWidth;
        canvas.height = preview.videoHeight;
        canvas.getContext("2d").drawImage(preview, 0, 0);
        return fetch(root.dataset.browserUrl, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image: canvas.toDataURL("image/jpeg", 0.85) })
        });
    }

    async function scanOnce() {
        if (done || busy) return;
        busy = true;
        try {
            const res = await requestRecognition();
            if (!res) return;
            const data = await res.json();

            if (data.user_id) {
                done = true;
                clearInterval(timer);
                stopCamera();
                setStatus("Đã nhận diện, đang mở ngăn…", "ok");
                form.submit();
                return;
            }
            if (data.spoof) {
                // Khớp người nhưng anti-spoofing chặn. Vẫn quét tiếp vì
                // khoảng 5% người thật bị từ chối oan, khung sau có thể qua.
                showSpoof(data.message);
                return;
            }
            spoofShownAt = 0;
            if (data.error === "no_frame") {
                setStatus("Camera chưa sẵn sàng…");
            } else if (data.confidence > 0) {
                setStatus("Chưa đủ chắc chắn (" + data.confidence.toFixed(2)
                          + "). Nhìn thẳng vào camera.");
            } else {
                setStatus("Đang tìm khuôn mặt…");
            }
        } catch (e) {
            // mạng chập chờn: bỏ qua, lần quét sau thử lại
        } finally {
            busy = false;
        }
    }

    async function start() {
        if (backend) {
            preview.addEventListener("error", function () {
                setStatus("Không mở được Pi Camera. Vui lòng dùng mật khẩu.", "warn");
            });
            setStatus("Đang nhận diện khuôn mặt…");
        } else {
            try {
                const stream = await navigator.mediaDevices.getUserMedia({
                    video: { width: 640, height: 480, facingMode: "user" }
                });
                preview.srcObject = stream;
                await new Promise(r => preview.onloadedmetadata = r);
                setStatus("Đang nhận diện khuôn mặt…");
            } catch (e) {
                setStatus("Không mở được camera. Hãy cấp quyền truy cập camera.", "warn");
                return;
            }
        }
        timer = setInterval(scanOnce, SCAN_MS);
    }

    window.addEventListener("pagehide", stopCamera);
    start();
})();
