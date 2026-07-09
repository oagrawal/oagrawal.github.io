// Editorial site interactions (all pages): magnetic links, scroll-reveal,
// view-all projects toggle (homepage only), dark-mode toggle.

// Magnetic links — pull toward the cursor within the element's box (max ~8px)
const MAG_STRENGTH = 8;
document.querySelectorAll('.mag').forEach(el => {
    el.addEventListener('mousemove', e => {
        const r = el.getBoundingClientRect();
        const x = ((e.clientX - r.left - r.width / 2) / r.width) * MAG_STRENGTH;
        const y = ((e.clientY - r.top - r.height / 2) / r.height) * MAG_STRENGTH;
        el.style.transform = `translate(${x}px, ${y}px)`;
    });
    el.addEventListener('mouseleave', () => {
        el.style.transform = '';
    });
});

// Scroll-reveal — reveals once, doesn't re-trigger
const revealObserver = new IntersectionObserver(entries => {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            entry.target.classList.add('in');
            revealObserver.unobserve(entry.target);
        }
    });
}, { threshold: 0.1 });

document.querySelectorAll('.reveal').forEach(el => revealObserver.observe(el));

// View all projects (homepage only)
const moreProjects = document.getElementById('more-projects');
const viewAll = document.getElementById('view-all');
if (viewAll && moreProjects) {
    viewAll.addEventListener('click', () => {
        moreProjects.hidden = !moreProjects.hidden;
        viewAll.textContent = moreProjects.hidden ? 'View all 13 projects →' : 'Show fewer →';
    });
}

// Dark-mode toggle (initial theme is applied inline in <head> to avoid a flash)
const themeToggle = document.querySelector('.v2-theme');
if (themeToggle) {
    const setThemeLabel = () => {
        themeToggle.textContent = document.body.dataset.theme === 'dark' ? 'light' : 'dark';
    };
    setThemeLabel();
    themeToggle.addEventListener('click', () => {
        const next = document.body.dataset.theme === 'dark' ? 'light' : 'dark';
        if (next === 'dark') {
            document.body.dataset.theme = 'dark';
        } else {
            delete document.body.dataset.theme;
        }
        try {
            localStorage.setItem('v2-theme', next);
        } catch (e) {}
        setThemeLabel();
    });
}
