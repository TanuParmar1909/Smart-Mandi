document.addEventListener("DOMContentLoaded", function () {
    const navLinks = document.querySelectorAll('.nav-links a[href^="#"], .hero-buttons a[href^="#"]');

    navLinks.forEach(function (link) {
        link.addEventListener("click", function (event) {
            const targetId = this.getAttribute("href");
            if (targetId && targetId.startsWith("#")) {
                const target = document.querySelector(targetId);
                if (target) {
                    event.preventDefault();
                    target.scrollIntoView({ behavior: "smooth" });
                }
            }
        });
    });

    const sections = document.querySelectorAll("section[id], footer[id]");
    const observer = new IntersectionObserver(
        function (entries) {
            entries.forEach(function (entry) {
                if (entry.isIntersecting) {
                    navLinks.forEach(function (link) {
                        link.classList.remove("active");
                    });
                    const activeLink = document.querySelector(
                        '.nav-links a[href="#' + entry.target.id + '"]'
                    );
                    if (activeLink) {
                        activeLink.classList.add("active");
                    }
                }
            });
        },
        { threshold: 0.3 }
    );

    sections.forEach(function (section) {
        observer.observe(section);
    });

    const copyright = document.querySelector(".copyright");
    if (copyright) {
        copyright.textContent =
            "© " + new Date().getFullYear() + " MandiAI (AgriSmart UI). All Rights Reserved.";
    }
});
