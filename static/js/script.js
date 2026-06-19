/**
 * DiabetesAI – Main JavaScript
 * Dark mode, scroll effects, form validation, counter animations
 */

(function () {
    'use strict';

    // -----------------------------------------------------------------------
    // Dark Mode Toggle
    // -----------------------------------------------------------------------
    const themeToggle = document.getElementById('themeToggle');
    const themeIcon = document.getElementById('themeIcon');
    const html = document.documentElement;

    // Restore saved theme preference
    const savedTheme = localStorage.getItem('diabetes-ai-theme') || 'light';
    html.setAttribute('data-theme', savedTheme);
    updateThemeIcon(savedTheme);

    if (themeToggle) {
        themeToggle.addEventListener('click', () => {
            const current = html.getAttribute('data-theme');
            const next = current === 'dark' ? 'light' : 'dark';
            html.setAttribute('data-theme', next);
            localStorage.setItem('diabetes-ai-theme', next);
            updateThemeIcon(next);
        });
    }

    function updateThemeIcon(theme) {
        if (!themeIcon) return;
        themeIcon.className = theme === 'dark' ? 'fas fa-sun' : 'fas fa-moon';
    }

    // -----------------------------------------------------------------------
    // Navbar Scroll Effect
    // -----------------------------------------------------------------------
    const navbar = document.getElementById('mainNav');

    window.addEventListener('scroll', () => {
        if (navbar) {
            navbar.classList.toggle('scrolled', window.scrollY > 50);
        }

        // Scroll to top button visibility
        const scrollBtn = document.getElementById('scrollTopBtn');
        if (scrollBtn) {
            scrollBtn.classList.toggle('visible', window.scrollY > 400);
        }
    });

    // -----------------------------------------------------------------------
    // Scroll to Top
    // -----------------------------------------------------------------------
    const scrollTopBtn = document.getElementById('scrollTopBtn');
    if (scrollTopBtn) {
        scrollTopBtn.addEventListener('click', () => {
            window.scrollTo({ top: 0, behavior: 'smooth' });
        });
    }

    // -----------------------------------------------------------------------
    // Smooth Scrolling for Anchor Links
    // -----------------------------------------------------------------------
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            const targetId = this.getAttribute('href');
            if (targetId === '#') return;

            const target = document.querySelector(targetId);
            if (target) {
                e.preventDefault();
                const navHeight = navbar ? navbar.offsetHeight : 70;
                const targetPos = target.getBoundingClientRect().top + window.scrollY - navHeight;
                window.scrollTo({ top: targetPos, behavior: 'smooth' });
            }
        });
    });

    // -----------------------------------------------------------------------
    // Counter Animation for Statistics
    // -----------------------------------------------------------------------
    function animateCounter(element, target, duration = 1500) {
        const start = 0;
        const isFloat = String(target).includes('.');
        const startTime = performance.now();

        function update(currentTime) {
            const elapsed = currentTime - startTime;
            const progress = Math.min(elapsed / duration, 1);
            // Ease out cubic
            const eased = 1 - Math.pow(1 - progress, 3);
            const current = start + (target - start) * eased;

            element.textContent = isFloat
                ? current.toFixed(1)
                : Math.floor(current);

            if (progress < 1) {
                requestAnimationFrame(update);
            } else {
                element.textContent = isFloat ? target.toFixed(1) : target;
            }
        }

        requestAnimationFrame(update);
    }

    // Intersection Observer for counter animation on scroll
    const statNumbers = document.querySelectorAll('.stat-number[data-target]');
    if (statNumbers.length > 0) {
        const counterObserver = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    const el = entry.target;
                    const target = parseFloat(el.dataset.target) || 0;
                    animateCounter(el, target);
                    counterObserver.unobserve(el);
                }
            });
        }, { threshold: 0.5 });

        statNumbers.forEach(el => counterObserver.observe(el));
    }

    // -----------------------------------------------------------------------
    // Scroll-triggered Animations
    // -----------------------------------------------------------------------
    // Exclude result-page cards so Chart.js can measure visible canvas size
    const scrollElements = document.querySelectorAll(
        '.feature-card, .stat-card, .stats-section .glass-card, .features-section .glass-card, .predict-section .glass-card'
    );
    const scrollObserver = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('visible');
                scrollObserver.unobserve(entry.target);
            }
        });
    }, { threshold: 0.1, rootMargin: '0px 0px -50px 0px' });

    scrollElements.forEach(el => {
        el.classList.add('animate-on-scroll');
        scrollObserver.observe(el);
    });

    // -----------------------------------------------------------------------
    // Bootstrap Form Validation
    // -----------------------------------------------------------------------
    const predictionForm = document.getElementById('predictionForm');
    if (predictionForm) {
        predictionForm.addEventListener('submit', function (event) {
            if (!predictionForm.checkValidity()) {
                event.preventDefault();
                event.stopPropagation();
            }
            predictionForm.classList.add('was-validated');
        });

        // Real-time validation feedback
        predictionForm.querySelectorAll('.glass-input').forEach(input => {
            input.addEventListener('input', () => {
                if (predictionForm.classList.contains('was-validated')) {
                    input.checkValidity()
                        ? input.classList.remove('is-invalid')
                        : input.classList.add('is-invalid');
                }
            });
        });
    }

    // -----------------------------------------------------------------------
    // Auto-dismiss flash messages after 5 seconds
    // -----------------------------------------------------------------------
    document.querySelectorAll('.flash-container .alert').forEach(alert => {
        setTimeout(() => {
            const bsAlert = bootstrap.Alert.getOrCreateInstance(alert);
            bsAlert.close();
        }, 5000);
    });

})();
