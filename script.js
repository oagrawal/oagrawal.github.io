// Hover Effect for Cards
function hoverEffect(card) {}

const sections = document.querySelectorAll('#projects, #experience');

const observer = new IntersectionObserver(entries => {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            entry.target.classList.add('active');
            observer.unobserve(entry.target); // Optional: Stop observing once it's been animated
        }
    });
});

sections.forEach(section => {
    observer.observe(section);
});
