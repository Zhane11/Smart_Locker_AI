/* Đăng ký khuôn mặt do admin mở từ web, người dùng làm ở kiosk.
 * Trang web admin và màn kiosk cùng dùng file này. Mọi trạng thái (bước, đếm ngược, kết quả)
 * nằm ở server; hai trang chỉ hỏi /status.json và vẽ lại, nên luôn giống nhau.
 * Đọc cấu hình từ #remoteFace: data-id, data-side (web|kiosk), data-status, data-action
 * (URL có "__ACTION__"), data-home (kiosk: về đâu khi phiên đóng). */
(function () {
    const root = document.getElementById("remoteFace");
    if (!root) return;
    const sid = parseInt(root.dataset.id, 10);
    const side = root.dataset.side;
    const statusUrl = root.dataset.status;
    const actionUrl = root.dataset.action;
    const homeUrl = root.dataset.home;

    const $ = (id) => document.getElementById(id);
    const stepNumber = $("step-number"), stepText = $("step-text"), stepBadge = $("step-badge");
    const arrow = $("direction-arrow"), oval = $("oval"), statusBox = $("status");
    const countdownEl = $("countdown-overlay"), captureBtn = $("capture-btn"), skipBtn = $("skip-btn");
    const controls = $("control-section"), complete = $("complete-section"), ended = $("ended-section");
    const faceCount = $("face-count"), kioskState = $("kiosk-state");
    const dots = document.querySelectorAll(".progress-dots .dot");

    let busy = false, leaving = false, lastCount = null;

    function post(action) {
        if (busy) return;
        busy = true;
        fetch(actionUrl.replace("__ACTION__", action), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ id: sid })
        }).then((r) => r.json()).then((d) => {
            if (d && d.state) render(d.state);
            if (d && !d.ok && d.message) showStatus("alert alert-warning", d.message);
        }).catch(() => showStatus("alert alert-danger", "Lỗi kết nối server."))
          .finally(() => { busy = false; });
    }

    function showStatus(cls, text) {
        statusBox.className = cls;
        statusBox.textContent = text;
    }

    function setLabel(btn, text) {
        const label = btn.querySelector(".btn-label");
        if (label) label.textContent = text; else btn.textContent = text;
    }

    function render(s) {
        if (!s || s.id !== sid) {          // phiên khác đã thay phiên này, hoặc server khởi động lại
            s = { phase: "cancelled", message: "Phiên đăng ký này đã đóng." };
        }
        const live = ["ready", "countdown", "processing", "done"].indexOf(s.phase) !== -1;

        if (faceCount && s.face_count !== undefined && s.face_count !== null) {
            faceCount.textContent = s.face_count;
        }
        if (kioskState && side === "web") {
            kioskState.className = "badge " + (s.kiosk_open ? "bg-success" : "bg-warning text-dark");
            kioskState.textContent = s.kiosk_open
                ? "Màn kiosk đang hiện trang đăng ký"
                : "Chờ màn kiosk (kiosk đang có người dùng thì sẽ chuyển khi về màn hình chính)";
        }

        if (!live) {
            controls.style.display = "none";
            complete.style.display = "none";
            ended.style.display = "block";
            arrow.style.display = "none";
            countdownEl.style.display = "none";
            showStatus("alert alert-secondary", s.message || "Phiên đăng ký đã đóng.");
            // Phiên đóng ở bên nào (huỷ/xong trên kiosk hay trên web, hết giờ) thì cả hai bên
            // cùng quay về: kiosk về màn hình chính, web về danh sách Đăng ký khuôn mặt.
            if (homeUrl && !leaving) {
                leaving = true;
                setTimeout(() => { window.location.href = homeUrl; }, side === "kiosk" ? 3000 : 2000);
            }
            return;
        }
        ended.style.display = "none";

        const steps = s.steps, i = Math.min(s.step, steps.length - 1), info = s.step_info;
        for (let k = 0; k < dots.length; k++) {
            dots[k].className = "dot";
            if (s.done_steps.indexOf(k) !== -1) dots[k].classList.add("done");
        }

        if (s.phase === "done") {
            controls.style.display = "none";
            complete.style.display = "block";
            arrow.style.display = "none";
            countdownEl.style.display = "none";
            oval.className = "success";
            stepBadge.textContent = "✓";
            showStatus("alert alert-success", s.message);
            return;
        }
        controls.style.display = "block";
        complete.style.display = "none";
        dots[i].classList.add("active");
        stepNumber.textContent = "Bước " + (i + 1) + " / " + steps.length;
        stepText.textContent = info.text;
        stepBadge.textContent = (i + 1) + "/" + steps.length;
        if (info.arrow) {
            arrow.textContent = info.arrow;
            arrow.className = info.cls;
            arrow.style.display = "block";
        } else {
            arrow.style.display = "none";
        }

        if (s.phase === "countdown") {
            const n = Math.max(1, Math.ceil(s.countdown_left / 0.7));
            if (countdownEl.textContent !== String(n)) {
                countdownEl.textContent = n;
                countdownEl.className = "";
                void countdownEl.offsetWidth;
                countdownEl.className = "pop";
            }
            countdownEl.style.display = "block";
            oval.className = "";
            showStatus("alert alert-info", "Giữ yên, chuẩn bị chụp...");
        } else {
            countdownEl.style.display = "none";
            if (s.phase === "processing") {
                oval.className = "scanning";
            } else {
                oval.className = s.ok === true ? "success" : s.ok === false ? "fail" : "";
            }
            showStatus(s.ok === false ? "alert alert-danger" : s.ok === true ? "alert alert-success"
                       : "alert alert-info", s.message);
        }

        const ready = s.phase === "ready";
        captureBtn.disabled = !ready;
        setLabel(captureBtn, s.ok === false ? "Thử lại" : "Chụp");
        skipBtn.style.display = ready && s.step > 0 ? "block" : "none";
        if (lastCount !== s.face_count) lastCount = s.face_count;
    }

    function poll() {
        if (leaving) return;
        fetch(statusUrl, { cache: "no-store" })
            .then((r) => r.json()).then(render)
            .catch(() => {})
            .finally(() => setTimeout(poll, 350));
    }

    captureBtn.addEventListener("click", () => post("capture"));
    skipBtn.addEventListener("click", () => post("skip"));
    document.querySelectorAll("[data-remote-action]").forEach((el) => {
        el.addEventListener("click", (e) => {
            e.preventDefault();
            const act = el.dataset.remoteAction;
            if (act === "finish" && el.dataset.confirm && !window.confirm(el.dataset.confirm)) return;
            post(act);
        });
    });

    poll();
})();
