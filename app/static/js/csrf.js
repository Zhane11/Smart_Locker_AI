/* Gắn token chống CSRF vào mọi request fetch POST/PUT/PATCH/DELETE cùng nguồn.
 * Token lấy từ <meta name="csrf-token"> do layout gốc in ra. Nạp file này trong
 * <head>, trước mọi script khác, để các trang không phải tự thêm header.
 * Form HTML thường thì có ô ẩn csrf_token riêng, không cần file này. */
(function () {
    const meta = document.querySelector('meta[name="csrf-token"]');
    if (!meta || !window.fetch) return;
    const token = meta.getAttribute("content");
    const SAFE = ["GET", "HEAD", "OPTIONS", "TRACE"];
    const originalFetch = window.fetch.bind(window);

    window.fetch = function (input, init) {
        init = init || {};
        const isRequest = typeof Request !== "undefined" && input instanceof Request;
        const method = String(init.method || (isRequest ? input.method : "GET")).toUpperCase();
        const url = new URL(isRequest ? input.url : String(input), window.location.href);

        if (SAFE.indexOf(method) === -1 && url.origin === window.location.origin) {
            const headers = new Headers(init.headers || (isRequest ? input.headers : undefined));
            if (!headers.has("X-CSRFToken")) headers.set("X-CSRFToken", token);
            init = Object.assign({}, init, { headers: headers });
        }
        return originalFetch(input, init);
    };
})();
