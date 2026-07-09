// Shared utilities used across all 5 variations.

const { useState, useEffect, useRef, useCallback, useMemo } = React;

// Each artboard simulates a "site". We give them an internal viewport with
// scrolling so we see the whole experience inside the artboard frame.
function SiteFrame({ width = 1100, height = 760, theme = 'light', children, style }) {
  return (
    <div
      className="ab-scope"
      style={{
        width, height, overflow: 'hidden',
        background: theme === 'dark' ? '#0a0a0a' : '#fff',
        color: theme === 'dark' ? '#e9e6e0' : '#1a1a1a',
        position: 'relative',
        ...style,
      }}
    >
      <div style={{ width: '100%', height: '100%', overflow: 'auto', overflowX: 'hidden' }}>
        {children}
      </div>
    </div>
  );
}

// Tag chip that adapts to current variation
function Tag({ children, style }) {
  return <span style={{
    display: 'inline-block', fontSize: 11, padding: '2px 8px', borderRadius: 99,
    background: 'rgba(0,0,0,0.06)', color: 'inherit', letterSpacing: 0.2,
    ...style,
  }}>{children}</span>;
}

// Reactive background — soft pointer-following blob mesh (used in v5)
function ReactiveMesh({ colors = ['#ffb280', '#ffd9b8', '#ffe6cc'], dark = false }) {
  const ref = useRef(null);
  const rafRef = useRef(null);
  const target = useRef({ x: 0.5, y: 0.4 });
  const cur = useRef({ x: 0.5, y: 0.4 });
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const onMove = (e) => {
      const rect = el.getBoundingClientRect();
      target.current.x = (e.clientX - rect.left) / rect.width;
      target.current.y = (e.clientY - rect.top) / rect.height;
    };
    const tick = () => {
      cur.current.x += (target.current.x - cur.current.x) * 0.08;
      cur.current.y += (target.current.y - cur.current.y) * 0.08;
      el.style.setProperty('--mx', cur.current.x.toFixed(3));
      el.style.setProperty('--my', cur.current.y.toFixed(3));
      rafRef.current = requestAnimationFrame(tick);
    };
    el.addEventListener('mousemove', onMove);
    rafRef.current = requestAnimationFrame(tick);
    return () => { el.removeEventListener('mousemove', onMove); cancelAnimationFrame(rafRef.current); };
  }, []);
  return (
    <div ref={ref} style={{
      position: 'absolute', inset: 0, overflow: 'hidden', pointerEvents: 'none',
      background: dark ? '#0a0a0a' : '#fafaf7',
    }}>
      <div style={{
        position: 'absolute', inset: '-20%',
        background: `radial-gradient(40% 35% at calc(var(--mx,.5) * 100%) calc(var(--my,.4) * 100%), ${colors[0]}, transparent 60%),
                     radial-gradient(50% 45% at calc((1 - var(--mx,.5)) * 100%) calc((1 - var(--my,.4)) * 100%), ${colors[1]}, transparent 60%),
                     radial-gradient(35% 30% at 50% 80%, ${colors[2]}, transparent 65%)`,
        filter: 'blur(40px)',
        opacity: dark ? 0.35 : 0.6,
      }} />
    </div>
  );
}

// ASCII / character rain background (used in v1-terminal variant b)
function CharRain({ char = '01', color = '#c96442', density = 60 }) {
  const ref = useRef(null);
  useEffect(() => {
    const cv = ref.current; if (!cv) return;
    const ctx = cv.getContext('2d');
    let raf, w, h;
    const cols = [];
    const setSize = () => {
      w = cv.width = cv.offsetWidth * 2;
      h = cv.height = cv.offsetHeight * 2;
      const colW = 14 * 2;
      const n = Math.floor(w / colW);
      cols.length = 0;
      for (let i = 0; i < n; i++) cols.push({ y: Math.random() * h, speed: 1 + Math.random() * 2 });
    };
    setSize();
    const draw = () => {
      ctx.fillStyle = 'rgba(10,10,10,0.08)';
      ctx.fillRect(0, 0, w, h);
      ctx.font = '20px "JetBrains Mono", monospace';
      ctx.fillStyle = color;
      cols.forEach((c, i) => {
        const ch = char[Math.floor(Math.random() * char.length)];
        ctx.fillText(ch, i * 28, c.y);
        c.y += c.speed * 4;
        if (c.y > h && Math.random() > 0.97) c.y = 0;
      });
      raf = requestAnimationFrame(draw);
    };
    draw();
    const onR = () => setSize();
    window.addEventListener('resize', onR);
    return () => { cancelAnimationFrame(raf); window.removeEventListener('resize', onR); };
  }, [char, color]);
  return <canvas ref={ref} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', opacity: 0.5 }} />;
}

// Particle field — quiet drifting dots that connect when close (v5 alt)
function ParticleField({ color = '#c96442', count = 60, dark = false }) {
  const ref = useRef(null);
  useEffect(() => {
    const cv = ref.current; if (!cv) return;
    const ctx = cv.getContext('2d');
    let raf, w, h, pts = [];
    const setSize = () => {
      w = cv.width = cv.offsetWidth * 2;
      h = cv.height = cv.offsetHeight * 2;
      pts = Array.from({ length: count }).map(() => ({
        x: Math.random() * w, y: Math.random() * h,
        vx: (Math.random() - 0.5) * 0.4,
        vy: (Math.random() - 0.5) * 0.4,
      }));
    };
    setSize();
    const draw = () => {
      ctx.clearRect(0, 0, w, h);
      pts.forEach(p => {
        p.x += p.vx; p.y += p.vy;
        if (p.x < 0 || p.x > w) p.vx *= -1;
        if (p.y < 0 || p.y > h) p.vy *= -1;
      });
      ctx.strokeStyle = color;
      for (let i = 0; i < pts.length; i++) {
        for (let j = i + 1; j < pts.length; j++) {
          const dx = pts[i].x - pts[j].x, dy = pts[i].y - pts[j].y;
          const d = Math.sqrt(dx*dx + dy*dy);
          if (d < 180) {
            ctx.globalAlpha = (1 - d / 180) * 0.4;
            ctx.beginPath(); ctx.moveTo(pts[i].x, pts[i].y); ctx.lineTo(pts[j].x, pts[j].y); ctx.stroke();
          }
        }
      }
      ctx.globalAlpha = 1;
      ctx.fillStyle = color;
      pts.forEach(p => { ctx.beginPath(); ctx.arc(p.x, p.y, 2, 0, Math.PI*2); ctx.fill(); });
      raf = requestAnimationFrame(draw);
    };
    draw();
    const onR = () => setSize();
    window.addEventListener('resize', onR);
    return () => { cancelAnimationFrame(raf); window.removeEventListener('resize', onR); };
  }, [color, count]);
  return <canvas ref={ref} style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', opacity: dark ? 0.5 : 0.4 }} />;
}

// Grid background — subtle dot/grid pattern
function GridBg({ color = 'rgba(0,0,0,0.06)', size = 24, dot = false }) {
  return (
    <div style={{
      position: 'absolute', inset: 0, pointerEvents: 'none',
      backgroundImage: dot
        ? `radial-gradient(${color} 1px, transparent 1px)`
        : `linear-gradient(${color} 1px, transparent 1px), linear-gradient(90deg, ${color} 1px, transparent 1px)`,
      backgroundSize: `${size}px ${size}px`,
    }} />
  );
}

// Light/dark toggle pill
function ThemeToggle({ theme, setTheme, style, accent = '#c96442' }) {
  return (
    <button
      onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
      style={{
        border: '1px solid currentColor', background: 'transparent', color: 'inherit',
        padding: '4px 10px', borderRadius: 99, fontSize: 11, cursor: 'pointer',
        display: 'inline-flex', alignItems: 'center', gap: 6, fontFamily: 'inherit',
        ...style,
      }}
    >
      <i className={`fas fa-${theme === 'dark' ? 'sun' : 'moon'}`} style={{ fontSize: 10 }}></i>
      {theme === 'dark' ? 'light' : 'dark'}
    </button>
  );
}

// Project image placeholder — when image fails / missing, show striped placeholder
function ProjectImage({ src, alt, style, label }) {
  const [err, setErr] = useState(false);
  if (!src || err) {
    return (
      <div style={{
        ...style, display: 'flex', alignItems: 'center', justifyContent: 'center',
        background: `repeating-linear-gradient(135deg, rgba(0,0,0,0.04) 0 8px, rgba(0,0,0,0.07) 8px 16px)`,
        color: 'rgba(0,0,0,0.45)', fontFamily: 'JetBrains Mono, monospace', fontSize: 11,
      }}>
        {label || alt || 'image'}
      </div>
    );
  }
  return <img src={src} alt={alt} style={style} onError={() => setErr(true)} />;
}

Object.assign(window, {
  SiteFrame, Tag, ReactiveMesh, CharRain, ParticleField, GridBg, ThemeToggle, ProjectImage,
});
