/* Vuốt để cuộn trên kiosk.
 *
 * labwc trên Pi đặt mouseEmulation="yes" cho màn cảm ứng Waveshare, nên
 * Chromium nhận cú chạm thành chuột: vuốt chỉ là kéo chuột, trang không cuộn,
 * người dùng phải chạm trúng thanh cuộn nhỏ xíu. Đoạn này tự cuộn trang theo
 * ngón tay khi kéo bằng chuột (con trỏ mô phỏng từ cảm ứng), có trôi theo đà
 * khi buông tay. Đã kéo thì cú chạm đó không tính là bấm nút.
 *
 * Chỉ bật trên chính máy kiosk (body.kiosk-device). Cảm ứng thật
 * (pointerType "touch") để trình duyệt tự cuộn như bình thường.
 */
(function () {
    "use strict";
    if (!document.body.classList.contains("kiosk-device")) return;

    const SLOP = 12;          // px phải kéo trước khi tính là cuộn (dưới mức này vẫn là bấm)
    const FRICTION = 0.94;    // giảm đà mỗi khung hình khi buông tay

    let start = null;
    let dragging = false;
    let lastY = 0;
    let lastT = 0;
    let velocity = 0;         // px/ms, dương = ngón tay đi xuống
    let suppressClick = false;
    let raf = 0;

    function scroller() {
        return document.scrollingElement || document.documentElement;
    }

    function canScroll() {
        const s = scroller();
        return s.scrollHeight > s.clientHeight + 2;
    }

    document.addEventListener("pointerdown", function (e) {
        cancelAnimationFrame(raf);
        if (e.pointerType !== "mouse" || e.button !== 0) return;
        if (document.body.classList.contains("saver-on")) return;
        if (e.target.closest("input, textarea, select, .osk, [data-no-dragscroll]")) return;
        if (!canScroll()) return;
        start = e.clientY;
        lastY = e.clientY;
        lastT = e.timeStamp;
        velocity = 0;
        dragging = false;
    }, true);

    document.addEventListener("pointermove", function (e) {
        if (start === null) return;
        if (!(e.buttons & 1)) { start = null; dragging = false; return; }
        if (!dragging) {
            if (Math.abs(e.clientY - start) < SLOP) return;
            dragging = true;
        }
        const dy = e.clientY - lastY;
        scroller().scrollTop -= dy;
        const dt = Math.max(1, e.timeStamp - lastT);
        velocity = 0.8 * (dy / dt) + 0.2 * velocity;
        lastY = e.clientY;
        lastT = e.timeStamp;
        e.preventDefault();
    }, true);

    function end(e) {
        if (start === null) return;
        start = null;
        if (!dragging) return;
        dragging = false;

        // Cú "click" ngay sau khi nhấc tay không được bấm nút nằm dưới ngón tay.
        suppressClick = true;
        setTimeout(function () { suppressClick = false; }, 400);

        // Dừng tay rồi mới nhấc thì không trôi.
        let v = (e.timeStamp - lastT > 80) ? 0 : velocity * 16;
        function step() {
            if (Math.abs(v) < 0.5) return;
            scroller().scrollTop -= v;
            v *= FRICTION;
            raf = requestAnimationFrame(step);
        }
        raf = requestAnimationFrame(step);
    }

    document.addEventListener("pointerup", end, true);
    document.addEventListener("pointercancel", end, true);

    document.addEventListener("click", function (e) {
        if (!suppressClick) return;
        suppressClick = false;
        e.preventDefault();
        e.stopPropagation();
    }, true);
})();
