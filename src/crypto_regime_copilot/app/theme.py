"""Colors of the interface."""

import gradio as gr

# Palette: Sanzo Wada, A Dictionary of Color Combinations, no. 339: Violet
# Blue, Light Glaucous Blue, Ochraceous Salmon and English Red. The same colors
# are variables in assets/app.css: to change the palette, change both
THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(
        c50="#f4f0f8", c100="#ece6f3", c200="#cdbde0", c300="#a993c7",
        c400="#7f64a3", c500="#4d366b", c600="#45305f", c700="#3b2853",
        c800="#2f2042", c900="#231831", c950="#171020", name="violet_blue",
    ),
    neutral_hue=gr.themes.Color(
        c50="#f7f3eb", c100="#efe8de", c200="#e4dcd2", c300="#d2c7bb",
        c400="#b3a79b", c500="#8d8279", c600="#6f6675", c700="#514857",
        c800="#3a3242", c900="#2d2538", c950="#1c1724", name="paper",
    ),
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_lg,
).set(
    body_background_fill="#F7F3EB",
    body_text_color="#2D2538",
)

# The palette is made for a light page, so the dark mode of the browser is
# ignored. On small screens the side panel starts closed
FORCE_LIGHT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
    return;
  }
  if (window.innerWidth < 900) {
    const close = () => {
      const side = document.querySelector('.sidebar.right.open');
      if (!side) return setTimeout(close, 200);
      side.querySelector('.toggle-button')?.click();
    };
    close();
  }
}
"""
