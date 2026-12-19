// SIMPLE Worker: 정적 화면은 ASSETS, /api/* 만 여기서 처리.
export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (url.pathname === "/api/health") {
      return Response.json({ ok: true, time: new Date().toISOString(), r2: !!env.DATA });
    }

    // R2 에 올린 지표 자료 (JSON). 예: /api/data/demo_data.json
    if (url.pathname.startsWith("/api/data/")) {
      if (!env.DATA) return Response.json({ error: "R2 not bound" }, { status: 503 });
      const key = decodeURIComponent(url.pathname.slice("/api/data/".length));
      const obj = await env.DATA.get(key);
      if (!obj) return Response.json({ error: "not found" }, { status: 404 });
      return new Response(obj.body, {
        headers: { "Content-Type": "application/json", "Cache-Control": "public, max-age=300" },
      });
    }

    return env.ASSETS.fetch(request);
  },
};
