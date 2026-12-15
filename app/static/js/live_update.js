/* Trang quản trị tự cập nhật, không phải bấm F5.
 *
 * 1. Mỗi 2 giây hỏi /live/version (một chuỗi ngắn, đổi khi DB có dòng mới, bị
 *    sửa hoặc bị xoá). Chuỗi đổi thì tải lại chính trang này (cùng URL, cùng bộ
 *    lọc) ở nền và thay những vùng [data-live] đã khác. Không tải lại cả trang
 *    nên không nháy, không mất vị trí cuộn.
 *    - Đang gõ trong một ô, hoặc form trong vùng đã bị sửa mà chưa gửi, thì
 *      chưa thay vùng đó; thay khi người dùng gõ xong.
 *    - Tab bị ẩn thì ngừng hỏi; mở lại tab thì hỏi ngay.
 *
 * 2. Bộ đếm thời gian: phần tử có data-elapsed="N" (đếm lên) hoặc
 *    data-countdown="N" (đếm ngược) tự đổi chữ MỖI 1 GIÂY theo đồng hồ của
 *    trình duyệt, không đợi lần hỏi server kế tiếp. data-tick-key giữ mạch
 *    đếm khi phần tử được vẽ lại (số mới của server lệch ≤ 2 giây so với số
 *    đang đếm thì giữ số đang đếm, tránh số nhảy lùi). data-tick-format="ago"
 *    in một chữ số thập phân ("1,4 giây trước").
 *    Trang tự vẽ bằng JS thì gọi window.LiveTick.scan() sau khi vẽ.
 */
(function () {
    "use strict";

    const POLL_MS = 2000;
    const script = document.currentScript;
    const VERSION_URL = script && script.dataset.versionUrl;

    // ------------------------------------------------------------ bộ đếm
    const ticks = new Map();       // key -> {base, at, kind}
    const perElement = new WeakMap();

    function fmtDuration(sec) {
        sec = Math.max(0, Math.floor(sec));
        if (sec < 60) return sec + " giây";
        const m = Math.floor(sec / 60), s = sec % 60;
        return m + " phút " + (s < 10 ? "0" : "") + s + " giây";
    }

    function record(el) {
        const kind = el.dataset.countdown !== undefined ? "down" : "up";
        const raw = kind === "down" ? el.dataset.countdown : el.dataset.elapsed;
        const base = parseFloat(raw);
        if (isNaN(base)) return null;
        const now = performance.now();
        const key = el.dataset.tickKey;
        let rec = { base: base, at: now, kind: kind, raw: raw };
        if (key) {
            const old = ticks.get(key);
            if (old && old.kind === kind) {
                const predicted = old.base + (kind === "up" ? 1 : -1) * (now - old.at) / 1000;
                if (Math.abs(predicted - base) <= 2) {
                    rec = old;   // giữ mạch đếm đang chạy
                }
            }
            rec.raw = raw;
            rec.el = el;
            ticks.set(key, rec);
        }
        perElement.set(el, rec);
        return rec;
    }

    function render(el) {
        let rec = perElement.get(el);
        const raw = el.dataset.countdown !== undefined ? el.dataset.countdown : el.dataset.elapsed;
        if (!rec || rec.raw !== raw || (el.dataset.tickKey && rec.el !== el)) rec = record(el);
        if (!rec) return;
        const passed = (performance.now() - rec.at) / 1000;
        let text;
        if (rec.kind === "down") {
            text = fmtDuration(Math.ceil(rec.base - passed));
        } else if (el.dataset.tickFormat === "ago") {
            text = (rec.base + passed).toFixed(1).replace(".", ",") + " giây trước";
        } else {
            text = fmtDuration(rec.base + passed);
        }
        if (el.textContent !== text) el.textContent = text;
    }

    function scan() {
        document.querySelectorAll("[data-elapsed],[data-countdown]").forEach(render);
    }

    window.LiveTick = { scan: scan, format: fmtDuration };
    // 4 lần mỗi giây để chữ đổi đúng lúc tròn giây, chỉ ghi DOM khi chữ khác.
    setInterval(scan, 250);
    document.addEventListener("DOMContentLoaded", scan);

    // ------------------------------------------------------------ tự làm mới
    if (!VERSION_URL || !window.fetch || !window.DOMParser) return;

    let known = null;
    let pending = false;
    let stopped = false;
    let busy = false;

    function regions() {
        return Array.prototype.slice.call(document.querySelectorAll("[data-live][id]"));
    }

    // Mỗi lần render, Flask-WTF in một csrf_token khác; bỏ ra khi so sánh.
    function normalize(html) {
        return html
            .replace(/(name="csrf_token"[^>]*value=")[^"]*"/g, '$1"')
            .replace(/(value=")[^"]*("[^>]*name="csrf_token")/g, '$1$2')
            .replace(/\s+/g, " ")
            .trim();
    }

    function userIsEditing(region) {
        const active = document.activeElement;
        if (active && region.contains(active) &&
                /^(INPUT|TEXTAREA|SELECT)$/.test(active.tagName) &&
                !/^(submit|button|reset|checkbox|radio)$/i.test(active.type || "")) {
            return true;
        }
        const fields = region.querySelectorAll("input, textarea, select");
        for (let i = 0; i < fields.length; i++) {
            const f = fields[i];
            if (f.type === "hidden" || f.type === "submit" || f.type === "button") continue;
            if (f.tagName === "SELECT") {
                for (let j = 0; j < f.options.length; j++) {
                    if (f.options[j].selected !== f.options[j].defaultSelected) return true;
                }
            } else if (f.type === "checkbox" || f.type === "radio") {
                if (f.checked !== f.defaultChecked) return true;
            } else if (f.value !== f.defaultValue) {
                return true;
            }
        }
        // Đang bôi đen chữ trong vùng (để chép) thì cũng chờ
        const sel = window.getSelection && window.getSelection();
        if (sel && !sel.isCollapsed && sel.anchorNode && region.contains(sel.anchorNode)) return true;
        return false;
    }

    async function reloadRegions() {
        const list = regions();
        if (!list.length) return true;
        const res = await fetch(window.location.href, {
            cache: "no-store",
            credentials: "same-origin",
            headers: { "X-Live-Update": "1" },
        });
        // Hết phiên đăng nhập thì server chuyển về trang login: ngừng hẳn.
        if (res.redirected && new URL(res.url).pathname !== window.location.pathname) {
            stopped = true;
            return true;
        }
        if (!res.ok) return false;
        const doc = new DOMParser().parseFromString(await res.text(), "text/html");
        let done = true;
        list.forEach(function (region) {
            const fresh = doc.getElementById(region.id);
            if (!fresh) return;
            if (normalize(fresh.innerHTML) === normalize(region.innerHTML)) return;
            if (userIsEditing(region)) { done = false; return; }
            region.innerHTML = fresh.innerHTML;
            region.dispatchEvent(new CustomEvent("live:updated", { bubbles: true }));
        });
        scan();
        return done;
    }

    async function poll() {
        if (stopped || busy || document.hidden) return;
        busy = true;
        try {
            const res = await fetch(VERSION_URL, { cache: "no-store", credentials: "same-origin" });
            if (res.redirected || res.status === 401 || res.status === 403) { stopped = true; return; }
            if (!res.ok) return;
            const v = (await res.json()).v;
            if (known === null) { known = v; return; }
            if (v !== known || pending) {
                known = v;
                pending = !(await reloadRegions());
            }
        } catch (e) {
            /* mất mạng tạm thời: lần sau thử lại */
        } finally {
            busy = false;
        }
    }

    // File nạp trong <head> (trước script của trang, để LiveTick có sẵn), nên
    // phải đợi trang dựng xong mới biết có vùng [data-live] nào.
    function start() {
        if (!regions().length) return;
        poll();
        setInterval(poll, POLL_MS);
        document.addEventListener("visibilitychange", function () {
            if (!document.hidden) poll();
        });
    }
    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", start);
    } else {
        start();
    }
})();
