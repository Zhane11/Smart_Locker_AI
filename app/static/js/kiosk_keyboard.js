/* ===== Bàn phím ảo cho kiosk (màn cảm ứng không có bàn phím thật) =====
 *
 * Gắn vào ô nhập bằng thuộc tính data-osk:
 *   data-osk="vi"       chữ, gõ tiếng Việt kiểu Telex, tự viết hoa đầu từ
 *   data-osk="plain"    chữ/số/@._- không Telex (tên đăng nhập, email)
 *   data-osk="numeric"  chỉ số (mật khẩu, số điện thoại)
 *
 * Chỉ bật khi đang ở CHẾ ĐỘ KIOSK: trang mở trên chính Pi (body có class
 * kiosk-device, do server đặt) VÀ Chromium đang toàn màn hình (kiosk.sh mở
 * bằng --kiosk). Mở trang trên desktop của Pi để làm việc (cửa sổ thường, có
 * chuột và bàn phím) thì không hiện bàn phím ảo, không ẩn con trỏ.
 * Thử trên PC: thêm ?osk=1 vào URL.
 */
(function () {
    // Cửa sổ chiếm trọn màn hình = Chromium --kiosk (hoặc đang bấm F11).
    // Cửa sổ thường luôn nhỏ hơn màn hình vì có thanh tiêu đề và taskbar.
    const fullscreen = Math.abs(window.innerWidth - screen.width) < 4
        && Math.abs(window.innerHeight - screen.height) < 4;
    if (document.body.classList.contains("kiosk-device") && fullscreen) {
        document.body.classList.add("kiosk-fullscreen");   // CSS ẩn con trỏ theo class này
    }

    const enabled = document.body.classList.contains("kiosk-fullscreen")
        || new URLSearchParams(location.search).get("osk") === "1";
    if (!enabled) return;

    const inputs = document.querySelectorAll("input[data-osk]");
    if (!inputs.length) return;

    /* ---------------- Telex ---------------- */
    const FORMS = {
        "a": "aáàảãạ", "ă": "ăắằẳẵặ", "â": "âấầẩẫậ",
        "e": "eéèẻẽẹ", "ê": "êếềểễệ",
        "i": "iíìỉĩị",
        "o": "oóòỏõọ", "ô": "ôốồổỗộ", "ơ": "ơớờởỡợ",
        "u": "uúùủũụ", "ư": "ưứừửữự",
        "y": "yýỳỷỹỵ"
    };
    const TONE_KEYS = { s: 1, f: 2, r: 3, x: 4, j: 5, z: 0 };
    const HATTED = "ăâêôơư";

    // Tách 1 ký tự thành {base, tone, upper}. base là null nếu không phải nguyên âm.
    function split(ch) {
        const lower = ch.toLowerCase();
        const upper = ch !== lower;
        for (const base in FORMS) {
            const t = FORMS[base].indexOf(lower);
            if (t >= 0) return { base: base, tone: t, upper: upper };
        }
        return { base: null, tone: 0, upper: upper, ch: lower };
    }

    function join(p) {
        const ch = p.base ? FORMS[p.base][p.tone] : p.ch;
        return p.upper ? ch.toUpperCase() : ch;
    }

    // Vị trí đặt dấu thanh trong từ (kiểu dấu mới: hoà, thuý).
    function tonePos(parts) {
        let e = -1;
        for (let i = parts.length - 1; i >= 0; i--) {
            if (parts[i].base) { e = i; break; }
        }
        if (e < 0) return -1;
        let s = e;
        while (s > 0 && parts[s - 1].base) s--;
        // "qu", "gi": u và i thuộc phụ âm đầu
        if (e > s && s > 0) {
            const prev = parts[s - 1].ch;
            if ((prev === "q" && parts[s].base === "u")
                || (prev === "g" && parts[s].base === "i")) s++;
        }
        for (let i = e; i >= s; i--) {
            if (parts[i].base === "ơ") return i;          // ươ: dấu trên ơ
        }
        for (let i = e; i >= s; i--) {
            if (HATTED.includes(parts[i].base)) return i;
        }
        const len = e - s + 1;
        if (len === 1) return s;
        if (e < parts.length - 1) return e;            // có phụ âm cuối
        if (len >= 3) return s + 1;
        const pair = parts[s].base + parts[e].base;
        return ["oa", "oe", "uy"].includes(pair) ? e : s;
    }

    // Xếp lại dấu thanh cho đúng chỗ sau khi đổi mũ/móc.
    function retone(parts, tone) {
        parts.forEach(p => { if (p.base) p.tone = 0; });
        const i = tonePos(parts);
        if (i >= 0) parts[i].tone = tone;
    }

    function currentTone(parts) {
        for (const p of parts) if (p.base && p.tone) return p.tone;
        return 0;
    }

    // Trả về từ mới nếu phím k là lệnh Telex, null nếu chỉ là chữ thường.
    function telex(word, k) {
        if (!word) return null;
        const parts = Array.from(word).map(split);
        const tone = currentTone(parts);
        const hasVowel = parts.some(p => p.base);

        if (k in TONE_KEYS) {
            if (!hasVowel) return null;
            const t = TONE_KEYS[k];
            if (t === tone && t !== 0) {            // gõ lại lần nữa: bỏ dấu
                retone(parts, 0);
                return parts.map(join).join("") + k;
            }
            retone(parts, t);
            return parts.map(join).join("");
        }

        const last = parts[parts.length - 1];
        if (k === "d" && !last.base && last.ch === "d") {
            last.ch = "đ";
            return parts.map(join).join("");
        }
        if (k === "d" && !last.base && last.ch === "đ") {
            last.ch = "d";
            return parts.map(join).join("") + "d";
        }

        if ("aeo".includes(k) || k === "w") {
            // chỉ xét cụm nguyên âm cuối
            let e = -1;
            for (let i = parts.length - 1; i >= 0; i--) if (parts[i].base) { e = i; break; }
            if (e < 0) return null;
            let s = e;
            while (s > 0 && parts[s - 1].base) s--;
            const idx = [];
            for (let i = s; i <= e; i++) idx.push(i);

            if (k !== "w") {
                const hat = { a: "â", e: "ê", o: "ô" }[k];
                const i = idx.slice().reverse().find(j => parts[j].base === k || parts[j].base === hat
                    || (k === "a" && parts[j].base === "ă") || (k === "o" && parts[j].base === "ơ"));
                if (i === undefined) return null;
                if (parts[i].base === hat) {        // aaa -> aa
                    parts[i].base = k;
                    retone(parts, tone);
                    return parts.map(join).join("") + k;
                }
                parts[i].base = hat;
                retone(parts, tone);
                return parts.map(join).join("");
            }

            // w: uo -> ươ, o -> ơ, u -> ư, a -> ă
            const bases = idx.map(j => parts[j].base).join("");
            const uo = bases.indexOf("uo");
            if (uo >= 0) {
                parts[idx[uo]].base = "ư";
                parts[idx[uo + 1]].base = "ơ";
            } else {
                const i = idx.slice().reverse().find(j => "oua".includes(parts[j].base));
                if (i === undefined) return null;
                parts[i].base = { o: "ơ", u: "ư", a: "ă" }[parts[i].base];
            }
            retone(parts, tone);
            return parts.map(join).join("");
        }
        return null;
    }

    /* ---------------- Giao diện ---------------- */
    const ROWS_TEXT = [
        ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "⌫"],
        ["q", "w", "e", "r", "t", "y", "u", "i", "o", "p"],
        ["a", "s", "d", "f", "g", "h", "j", "k", "l", "@"],
        ["⇧", "z", "x", "c", "v", "b", "n", "m", ".", "_", "-"],
        ["VI", " ", "Xong"]
    ];
    const ROWS_NUM = [
        ["1", "2", "3"], ["4", "5", "6"], ["7", "8", "9"], ["⌫", "0", "Xong"]
    ];

    const kb = document.createElement("div");
    kb.className = "osk";
    kb.hidden = true;
    document.body.appendChild(kb);

    let target = null;
    let shift = false;
    let useTelex = true;

    function render() {
        const mode = target ? target.dataset.osk : "plain";
        const rows = mode === "numeric" ? ROWS_NUM : ROWS_TEXT;
        kb.className = "osk" + (mode === "numeric" ? " osk--num" : "");
        kb.innerHTML = "";
        rows.forEach(row => {
            const r = document.createElement("div");
            r.className = "osk-row";
            row.forEach(key => {
                if (key === "VI" && mode !== "vi") return;
                const b = document.createElement("button");
                b.type = "button";
                b.className = "osk-key";
                b.dataset.key = key;
                let label = key;
                if (key === " ") { label = "dấu cách"; b.classList.add("osk-space"); }
                if (key === "Xong") b.classList.add("osk-done");
                if (key === "VI") { label = useTelex ? "Telex: bật" : "Telex: tắt"; b.classList.add("osk-wide"); }
                if (key === "⇧" && shift) b.classList.add("is-on");
                if (key.length === 1 && /[a-z]/.test(key) && shift) label = key.toUpperCase();
                b.textContent = label;
                r.appendChild(b);
            });
            kb.appendChild(r);
        });
    }

    // Vị trí con trỏ trong ô nhập. Người dùng chạm vào giữa chữ để sửa thì phải
    // chèn/xoá đúng chỗ đó, không phải cuối ô (lỗi thấy trên màn thật 1/12/2026:
    // "ab@gmail.com", chạm giữa b và @ rồi gõ c thì c nhảy ra sau "com").
    function caret() {
        const v = target.value;
        let start = target.selectionStart;
        let end = target.selectionEnd;
        if (start == null || end == null) { start = end = v.length; }
        return { start: Math.min(start, end), end: Math.max(start, end) };
    }

    function setText(text, pos) {
        target.value = text;
        try { target.setSelectionRange(pos, pos); } catch (e) { /* ô không hỗ trợ con trỏ */ }
    }

    function autoCaps(before) {
        // Tên người: viết hoa chữ đầu mỗi từ (xét chữ ngay trước con trỏ)
        return target.dataset.osk === "vi"
            && (before === "" || before.endsWith(" "));
    }

    function press(key) {
        if (!target) return;
        if (key === "Xong") { hide(); target.blur(); return; }
        if (key === "⇧") { shift = !shift; render(); return; }
        if (key === "VI") { useTelex = !useTelex; render(); return; }

        const v = target.value;
        const c = caret();
        const before = v.slice(0, c.start);
        const after = v.slice(c.end);
        if (key === "⌫") {
            if (c.end > c.start) setText(before + after, c.start);       // xoá vùng đang chọn
            else if (c.start > 0) {
                const cut = Array.from(before).slice(0, -1).join("");
                setText(cut + after, cut.length);
            } else return;
        } else if (key === " ") {
            setText(before + " " + after, c.start + 1);
        } else {
            const upper = shift || autoCaps(before);
            let head = null;
            if (target.dataset.osk === "vi" && useTelex && /[a-z]/.test(key)) {
                // Telex chỉ xét từ đang gõ, tính tới con trỏ
                const cut = before.lastIndexOf(" ") + 1;
                const changed = telex(before.slice(cut), key);
                if (changed !== null) head = before.slice(0, cut) + changed;
            }
            if (head === null) head = before + (upper ? key.toUpperCase() : key);
            setText(head + after, head.length);
            if (shift) { shift = false; render(); }
        }
        target.dispatchEvent(new Event("input", { bubbles: true }));
    }

    function show(input) {
        target = input;
        shift = false;
        render();
        kb.hidden = false;
        document.body.classList.add("osk-open");
        setTimeout(() => input.scrollIntoView({ block: "center" }), 50);
    }

    function hide() {
        kb.hidden = true;
        document.body.classList.remove("osk-open");
    }

    // pointerdown + preventDefault: bấm phím không làm ô nhập mất focus
    kb.addEventListener("pointerdown", function (e) {
        const b = e.target.closest(".osk-key");
        e.preventDefault();
        if (b) press(b.dataset.key);
    });

    inputs.forEach(input => {
        // Ô type="email"/"number" không cho đọc hay đặt vị trí con trỏ (Chromium trả
        // selectionStart = null), nên bàn phím không chèn được vào giữa chữ. Đổi sang
        // text; email giữ kiểm tra định dạng bằng pattern.
        if (input.type === "email") {
            input.type = "text";
            if (!input.pattern) input.pattern = "[^@\\s]+@[^@\\s]+\\.[^@\\s]+";
            if (!input.title) input.title = "Email dạng ten@vidu.com";
        } else if (input.type === "number") {
            input.type = "text";
        }
        input.setAttribute("inputmode", "none");   // chặn bàn phím hệ thống
        input.setAttribute("autocomplete", "off");
        input.addEventListener("focus", () => show(input));
    });

    // Chạm ra ngoài thì ẩn bàn phím. Dùng "click" chứ không dùng "pointerdown":
    // ẩn ngay lúc chạm xuống làm trang co lại (bỏ khoảng chừa cho bàn phím),
    // nút vừa chạm bị dời chỗ, lúc nhấc tay lên không trúng nút nữa, nên phải
    // bấm "Tiếp tục" hai lần. Đợi click xong mới ẩn thì nút nhận được cú bấm.
    //
    // Nhưng "trong hay ngoài" phải xét theo chỗ NGÓN TAY CHẠM XUỐNG. Chạm vào ô
    // nhập làm bàn phím hiện ra và trang dời lên để chừa chỗ, nên lúc nhấc tay
    // ô nhập đã chạy khỏi ngón tay. Nếu xét theo click thì bàn phím vừa bật đã
    // tắt ngay (lỗi thấy trên màn thật 30/9/2026).
    let downInside = false;
    document.addEventListener("pointerdown", function (e) {
        downInside = kb.contains(e.target) || !!e.target.closest("input[data-osk]");
    }, true);
    document.addEventListener("click", function (e) {
        if (kb.hidden || downInside) return;
        if (kb.contains(e.target) || e.target.matches("input[data-osk]")) return;
        hide();
    });

    // Cho phép kiểm thử Telex từ console: KioskTelex("tie", "e") -> "tiê"
    window.KioskTelex = telex;
})();
