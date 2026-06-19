/**
 * DiabetesAI – Loading Animation
 * Shows AI loading overlay on form submission
 */

(function () {
    'use strict';

    const overlay = document.getElementById('loadingOverlay');
    const form = document.getElementById('predictionForm');

    if (!form || !overlay) return;

    form.addEventListener('submit', function (e) {
        // Only show loader if form is valid
        if (!form.checkValidity()) return;

        // Show loading overlay
        overlay.classList.add('active');
        document.body.style.overflow = 'hidden';

        // Disable submit button to prevent double submission
        const submitBtn = document.getElementById('submitBtn');
        if (submitBtn) {
            submitBtn.disabled = true;
            submitBtn.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Analyzing...';
        }
    });

    // Hide overlay if user navigates back
    window.addEventListener('pageshow', function (event) {
        if (event.persisted) {
            overlay.classList.remove('active');
            document.body.style.overflow = '';
        }
    });

})();
