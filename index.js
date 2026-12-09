const copy = document.querySelector(".copy-bibtex-btn");
const status = copy.querySelector(".copy-text");
const citation = document.getElementById("bibtex-code");
let resetCopy;

copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(citation.textContent);
    copy.classList.add("copied");
  } catch {
    const range = document.createRange();
    range.selectNodeContents(citation);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    status.textContent = "Selected";
  }
  clearTimeout(resetCopy);
  resetCopy = setTimeout(() => {
    status.textContent = "Copy";
    copy.classList.remove("copied");
  }, 1500);
});

const backToTop = document.querySelector(".scroll-to-top");
const updateScrollButton = () => {
  backToTop.hidden = window.scrollY < 600;
  backToTop.classList.toggle("visible", !backToTop.hidden);
};
backToTop.addEventListener("click", () => window.scrollTo({ top: 0 }));
window.addEventListener("scroll", updateScrollButton, { passive: true });
updateScrollButton();
