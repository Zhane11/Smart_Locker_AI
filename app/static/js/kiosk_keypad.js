/* Bàn phím số cho các trang nhập mật khẩu ở kiosk.
 * Cần trong trang: input#password (ẩn), #display, .keypad-key[data-value],
 * nút #clear (xoá 1 số) và nút submit trong cùng form.
 *
 * Nếu có thêm input#user_code (ngăn chung) thì bàn phím chạy hai bước:
 *   bước 1 gõ mã người dùng (hiện rõ số), bấm ✓ để sang bước 2;
 *   bước 2 gõ mật khẩu (hiện chấm), bấm ✓ để gửi.
 * Nhập sai thì server trả lại mã vừa gõ trong input#user_code, trang mở thẳng
 * bước 2 để chỉ gõ lại mật khẩu. Muốn đổi mã thì bấm nút #backToCode (hoặc xoá
 * hết mật khẩu rồi bấm xoá thêm lần nữa). */
(function () {
    const input = document.getElementById("password");
    const codeInput = document.getElementById("user_code");
    const display = document.getElementById("display");
    const stepLabel = document.getElementById("keypadStep");
    const backBtn = document.getElementById("backToCode");
    if (!input || !display) return;

    const MAX = 12;
    const CODE_MAX = 6;
    let code = codeInput ? (codeInput.value || "").replace(/\D/g, "").slice(0, 10) : "";
    let stage = codeInput && !code ? "code" : "password";
    let value = "";

    const submitBtn = input.form.querySelector("[type=submit]");

    function render() {
        input.value = value;
        if (codeInput) codeInput.value = code;
        if (submitBtn && codeInput) {
            submitBtn.setAttribute("aria-label", stage === "code" ? "Tiếp tục" : "Mở tủ");
        }
        if (backBtn) backBtn.hidden = stage !== "password";
        display.innerHTML = "";

        if (stage === "code") {
            display.dataset.placeholder = "Nhập mã người dùng";
            display.classList.toggle("is-empty", code.length === 0);
            if (code) {
                const span = document.createElement("span");
                span.className = "keypad-code";
                span.textContent = code;
                display.appendChild(span);
            }
            if (stepLabel) stepLabel.textContent = "Bước 1/2 · Mã người dùng";
            return;
        }

        display.dataset.placeholder = "Nhập mật khẩu";
        display.classList.toggle("is-empty", value.length === 0);
        for (let i = 0; i < value.length; i++) {
            const dot = document.createElement("span");
            dot.className = "pin-dot";
            display.appendChild(dot);
        }
        if (stepLabel) stepLabel.textContent = "Bước 2/2 · Mật khẩu của mã " + code;
    }

    document.querySelectorAll(".keypad-key[data-value]").forEach(function (btn) {
        btn.addEventListener("click", function () {
            if (stage === "code") {
                if (code.length >= CODE_MAX) return;
                code += btn.dataset.value;
            } else {
                if (value.length >= MAX) return;
                value += btn.dataset.value;
            }
            render();
        });
    });

    const clear = document.getElementById("clear");
    if (clear) clear.addEventListener("click", function () {
        if (stage === "code") {
            code = code.slice(0, -1);
        } else if (value) {
            value = value.slice(0, -1);
        } else if (codeInput) {
            stage = "code";            // mật khẩu trống: quay lại sửa mã
        }
        render();
    });

    if (backBtn) backBtn.addEventListener("click", function () {
        stage = "code";
        value = "";
        render();
    });

    input.form.addEventListener("submit", function (e) {
        if (stage === "code") {
            e.preventDefault();
            if (code) { stage = "password"; render(); }
            return;
        }
        if (!value) e.preventDefault();   // chưa gõ gì thì không gửi
    });

    render();
})();
