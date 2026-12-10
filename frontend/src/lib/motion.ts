// Scroll behaviour that honours the user's reduced-motion setting. Explicit
// `behavior: "smooth"` in scrollIntoView is not covered by the global CSS rule.
export function scrollBehavior(): ScrollBehavior {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return "smooth";
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
}
