// V2 — EDITORIAL MINIMAL (Anthropic-like) — POLISHED
// Fraunces serif + Geist sans, magnetic links, scroll-reveal, split hero,
// project detail teaser, writing index, "now" strip.

const { PROFILE: P2, PROJECTS: PR2, EXPERIENCE: EX2, BLOG_POSTS: BL2 } = window.PORTFOLIO;
const { useState: useS2, useEffect: useE2, useRef: useR2 } = React;

// Magnetic link — link gently pulls toward cursor
function MagLink({ children, style, strength = 8 }) {
  const ref = useR2(null);
  const [t, setT] = useS2({ x: 0, y: 0 });
  return (
    <span
      ref={ref}
      onMouseMove={e => {
        const r = ref.current.getBoundingClientRect();
        setT({ x: ((e.clientX - r.left - r.width/2) / r.width) * strength, y: ((e.clientY - r.top - r.height/2) / r.height) * strength });
      }}
      onMouseLeave={() => setT({x:0,y:0})}
      style={{ display: 'inline-block', transform: `translate(${t.x}px, ${t.y}px)`, transition: 'transform 0.25s cubic-bezier(0.2,0.8,0.2,1)', cursor: 'pointer', ...style }}
    >{children}</span>
  );
}

// Scroll-reveal wrapper using IntersectionObserver
function Reveal({ children, delay = 0, style }) {
  const ref = useR2(null);
  const [vis, setVis] = useS2(false);
  useE2(() => {
    const el = ref.current; if (!el) return;
    // Observe within scrolling parent (artboard frame)
    const root = el.closest('[data-ab-scroll]') || null;
    const io = new IntersectionObserver(entries => {
      entries.forEach(e => { if (e.isIntersecting) { setVis(true); io.unobserve(el); } });
    }, { root, threshold: 0.1 });
    io.observe(el);
    return () => io.disconnect();
  }, []);
  return <div ref={ref} style={{ opacity: vis ? 1 : 0, transform: vis ? 'translateY(0)' : 'translateY(16px)', transition: `opacity 0.7s ${delay}ms cubic-bezier(0.2,0.8,0.2,1), transform 0.7s ${delay}ms cubic-bezier(0.2,0.8,0.2,1)`, ...style }}>{children}</div>;
}

function V2Editorial({ accent = '#c96442', theme = 'light', display = 'serif' }) {
  const isDark = theme === 'dark';
  const fg = isDark ? '#ebe7e0' : '#1a1815';
  const muted = isDark ? '#8a8680' : '#6e6963';
  const bg = isDark ? '#15130f' : '#faf8f3';
  const subtle = isDark ? '#1f1c17' : '#f0ece4';
  const border = isDark ? '#2a2620' : '#e7e1d6';
  const displayFont = display === 'serif' ? "'Fraunces', Georgia, serif" : "'Geist', sans-serif";

  return (
    <SiteFrame width={1100} height={760} theme={theme} style={{ background: bg, fontFamily: "'Geist', sans-serif", color: fg }}>
      <div data-ab-scroll style={{ width: '100%', height: '100%', overflow: 'auto', overflowX: 'hidden' }}>

        {/* nav */}
        <div style={{ position: 'sticky', top: 0, zIndex: 20, padding: '20px 56px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', background: bg + 'ee', backdropFilter: 'blur(10px)', borderBottom: `1px solid ${border}80` }}>
          <div style={{ fontFamily: displayFont, fontSize: 18, fontWeight: 400, letterSpacing: -0.3 }}>Om Agrawal</div>
          <div style={{ display: 'flex', gap: 28, fontSize: 13, color: muted }}>
            {['Work', 'Writing', 'Notes', 'Contact'].map(it => (
              <MagLink key={it}><span style={{ position: 'relative' }}>{it}</span></MagLink>
            ))}
          </div>
        </div>

        {/* hero — split: text left, photo right */}
        <Reveal>
          <div style={{ padding: '90px 56px 60px', display: 'grid', gridTemplateColumns: '1.4fr 1fr', gap: 60, alignItems: 'center' }}>
            <div>
              <div style={{ fontSize: 12, color: accent, letterSpacing: 1.5, textTransform: 'uppercase', marginBottom: 24 }}>Portfolio · 2026</div>
              <h1 style={{ fontFamily: displayFont, fontSize: 68, lineHeight: 1.05, margin: 0, fontWeight: 300, letterSpacing: -2 }}>
                I build things <em style={{ color: accent, fontStyle: 'italic', fontWeight: 400 }}>end-to-end</em> and write about it.
              </h1>
              <div style={{ marginTop: 32, fontSize: 16, lineHeight: 1.65, maxWidth: 480, color: muted }}>
                CS at UT Austin. Researching inference systems with UTNS. Joining Anduril this summer. Trained GPT-2 from scratch on 4 A100s; writing about the stack as I learn it.
              </div>
              <div style={{ marginTop: 36, display: 'flex', gap: 20, fontSize: 14 }}>
                <MagLink style={{ color: accent, borderBottom: `1px solid ${accent}` }}>See selected work →</MagLink>
                <MagLink style={{ color: muted }}>Read the blog →</MagLink>
              </div>
            </div>
            <div style={{ aspectRatio: '4/5', borderRadius: 6, overflow: 'hidden', background: subtle, position: 'relative' }}>
              <ProjectImage src="profile.jpg" alt="Om" label="portrait" style={{ width: '100%', height: '100%', objectFit: 'cover', filter: isDark ? 'brightness(0.9)' : 'none' }} />
            </div>
          </div>
        </Reveal>

        {/* "now" strip */}
        <div style={{ padding: '24px 56px', borderTop: `1px solid ${border}`, borderBottom: `1px solid ${border}`, display: 'flex', alignItems: 'center', gap: 18, fontSize: 13, color: muted }}>
          <span style={{ display: 'inline-block', width: 8, height: 8, borderRadius: '50%', background: accent, animation: 'pulse 2s ease-in-out infinite' }}></span>
          <span style={{ color: fg, fontWeight: 500 }}>Now</span>
          <span>Researching diffusion-model inference caching at UTNS.</span>
          <span style={{ marginLeft: 'auto', fontFamily: 'JetBrains Mono, monospace', fontSize: 11 }}>Austin · TX</span>
        </div>

        {/* selected work */}
        <div style={{ padding: '60px 56px 20px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 36 }}>
            <h2 style={{ fontFamily: displayFont, fontSize: 36, fontWeight: 400, margin: 0, letterSpacing: -0.5 }}>Selected work</h2>
            <span style={{ fontSize: 12, color: muted, fontFamily: 'JetBrains Mono, monospace' }}>2024 — 2026 · {PR2.length} projects</span>
          </div>
          {PR2.slice(0, 4).map((p, i) => (
            <Reveal key={p.id} delay={i * 80}>
              <div style={{ display: 'grid', gridTemplateColumns: '60px 1fr 280px', gap: 36, padding: '32px 0', borderTop: `1px solid ${border}`, alignItems: 'center', cursor: 'pointer' }}>
                <div style={{ fontSize: 12, color: muted, fontFamily: 'JetBrains Mono, monospace' }}>{String(i+1).padStart(2,'0')}/</div>
                <div>
                  <h3 style={{ fontFamily: displayFont, fontSize: 30, fontWeight: 400, margin: 0, letterSpacing: -0.4 }}>{p.title}</h3>
                  <p style={{ fontSize: 14, color: muted, lineHeight: 1.65, margin: '12px 0 16px', maxWidth: 540 }}>{p.blurb}</p>
                  <div style={{ display: 'flex', gap: 14, fontSize: 11, color: muted, fontFamily: 'JetBrains Mono, monospace', textTransform: 'uppercase', letterSpacing: 0.5 }}>
                    {p.tags.map((t, j) => <span key={t}>{t}{j < p.tags.length - 1 ? '' : ''}</span>).reduce((a, b, idx, arr) => idx < arr.length - 1 ? [...a, b, <span key={'s'+idx} style={{ color: muted }}>·</span>] : [...a, b], [])}
                  </div>
                </div>
                <div style={{ aspectRatio: '4/3', borderRadius: 4, overflow: 'hidden', background: subtle }}>
                  <ProjectImage src={p.img} alt={p.title} label={p.title} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                </div>
              </div>
            </Reveal>
          ))}
          <div style={{ padding: '24px 0 0', borderTop: `1px solid ${border}`, fontSize: 13, color: accent, fontFamily: displayFont, fontStyle: 'italic' }}>
            <MagLink>View all 9 projects →</MagLink>
          </div>
        </div>

        {/* writing */}
        <div style={{ padding: '60px 56px 40px', borderTop: `1px solid ${border}`, marginTop: 40 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 28 }}>
            <h2 style={{ fontFamily: displayFont, fontSize: 36, fontWeight: 400, margin: 0, letterSpacing: -0.5 }}>Recent writing</h2>
            <span style={{ fontSize: 12, color: muted, fontFamily: 'JetBrains Mono, monospace' }}>{BL2.length} posts</span>
          </div>
          {BL2.slice(0,5).map((b, i) => (
            <div key={i} style={{ display: 'grid', gridTemplateColumns: '120px 1fr 80px', padding: '18px 0', borderTop: `1px solid ${border}`, fontSize: 14, alignItems: 'center', cursor: 'pointer' }}>
              <span style={{ color: muted, fontSize: 12, fontFamily: 'JetBrains Mono, monospace' }}>{b.date}</span>
              <span style={{ fontFamily: displayFont, fontSize: 17 }}>{b.title}</span>
              <MagLink style={{ color: accent, textAlign: 'right', fontSize: 12, fontStyle: 'italic', fontFamily: displayFont }}>read →</MagLink>
            </div>
          ))}
        </div>

        {/* experience */}
        <div style={{ padding: '60px 56px 40px', borderTop: `1px solid ${border}`, marginTop: 20 }}>
          <h2 style={{ fontFamily: displayFont, fontSize: 36, fontWeight: 400, margin: '0 0 28px', letterSpacing: -0.5 }}>Experience</h2>
          {EX2.map((e, i) => (
            <div key={i} style={{ display: 'grid', gridTemplateColumns: '160px 1fr', gap: 24, padding: '20px 0', borderTop: `1px solid ${border}`, alignItems: 'baseline' }}>
              <div style={{ fontSize: 12, color: muted, fontFamily: 'JetBrains Mono, monospace' }}>{e.period}</div>
              <div>
                <div style={{ display: 'flex', alignItems: 'baseline', gap: 12, flexWrap: 'wrap' }}>
                  <span style={{ fontFamily: displayFont, fontSize: 22, fontWeight: 400 }}>{e.org}</span>
                  <span style={{ fontSize: 13, color: muted }}>{e.role}</span>
                  {e.highlight && <span style={{ fontSize: 10, padding: '2px 8px', border: `1px solid ${accent}`, color: accent, borderRadius: 99, letterSpacing: 0.5 }}>INCOMING</span>}
                </div>
                {e.bullets[0] && <div style={{ fontSize: 13, color: muted, lineHeight: 1.65, marginTop: 8, maxWidth: 640 }}>{e.bullets[0]}</div>}
              </div>
            </div>
          ))}
        </div>

        <div style={{ padding: '60px 56px 40px', borderTop: `1px solid ${border}` }}>
          <h2 style={{ fontFamily: displayFont, fontSize: 56, fontWeight: 300, margin: 0, letterSpacing: -1.5, fontStyle: 'italic' }}>
            Get in touch <span style={{ color: accent }}>→</span>
          </h2>
          <div style={{ marginTop: 18, fontSize: 16, color: muted }}>
            <MagLink style={{ borderBottom: `1px solid ${border}` }}>{P2.email}</MagLink> · <MagLink style={{ borderBottom: `1px solid ${border}` }}>github</MagLink> · <MagLink style={{ borderBottom: `1px solid ${border}` }}>linkedin</MagLink>
          </div>
        </div>

        <div style={{ padding: '24px 56px', borderTop: `1px solid ${border}`, fontSize: 11, color: muted, display: 'flex', justifyContent: 'space-between', fontFamily: 'JetBrains Mono, monospace' }}>
          <span>© 2026 Om Agrawal</span><span>Austin, TX</span>
        </div>
      </div>

      <style>{`@keyframes pulse { 0%,100% { opacity: 1; transform: scale(1); } 50% { opacity: 0.4; transform: scale(0.85); } }`}</style>
    </SiteFrame>
  );
}

window.V2Editorial = V2Editorial;
