// Site interactions (all pages): the dark-mode toggle.

// Dark-mode toggle (initial theme is applied inline in each page to avoid a flash)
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
