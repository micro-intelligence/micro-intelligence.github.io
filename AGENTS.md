# Agent Rules

- You may commit and push.
- Never add yourself as a co-author.
- Keep commits under about 200 lines. Use your best judgement.
- Use a plain hyphen "-" instead of em dashes (U+2014) in site text, code and docs.

## Site Style: "Grid"

Swiss/brutalist: huge heavy type, thick black rules, one red accent, mono labels. Plain HTML/CSS/JS, no build step.

### Colors (CSS variables in `styles.css`)

| Variable  | Light     | Dark      | Use                                   |
|-----------|-----------|-----------|---------------------------------------|
| `--bg`    | `#ffffff` | `#0b0b0b` | Page background                       |
| `--fg`    | `#0a0a0a` | `#f2f2f2` | Text, rules, borders                  |
| `--muted` | `#6b6b6b` | `#8a8a8a` | Secondary text, labels                |
| `--grid`  | `#ececec` | `#1b1b1b` | Faint fills (inline code)             |
| `--red`   | `#ff3b00` | `#ff4d14` | The only accent: numbers, cards, hover |

Always use the variables, never raw colors, so dark mode works. Text on red is `#fff`.

### Type

- `--display` Red Hat Display 900: headlines and titles. 700 for smaller headings.
- `--text` Red Hat Text 400: body copy.
- `--mono` Noto Sans Mono 500, often UPPERCASE in `[ BRACKETS ]`: labels, nav, metadata. Use the `.mono` class.

### Layout

- 12 equal columns with 40px side gutters (20px under 820px). Use `.cols` and place items with `grid-column`.
- Rules: 2px under the top bar, 3px above lists and tables, 1px between rows.
- Square corners. No shadows, gradients or rounded cards.
- Under 820px, things stack to full width. Check every page at phone width.

### Files

- `styles.css`: shared. Colors, top bar, toggle, hero, red `.card`, `.rows` link lists, footer.
- `article.css`: article pages. `articles.css` + `articles.js`: the article directory with tag filters.
- `theme.js`: the light/dark toggle. Saves the choice in localStorage.
- `index.html`: coming-soon page. `lander.html`: draft homepage for launch.
- `articles.html`: article directory. `articles/article.html`: article template.
- `image/`: site images, no external hosts. `favicon-32.png` (tab icon) and `apple-touch-icon.png` (180px) are plain red squares drawn with Pillow.

### Making a New Page

1. Copy the closest existing page. Keep the whole `<head>`, including the inline theme script before the stylesheets, which prevents a flash of the wrong theme.
2. Keep the top bar exactly as it is: "micro-intelligence" on the left, light/dark toggle on the right. Set `aria-current` on the active nav link. `[ INDEX ]` links to `articles.html`. Sections that don't exist yet are struck through with `<s class="off" aria-disabled="true">`; swap one for a link when its page ships, on every page.
3. Start `<main>` with the `.meta` row (`STATUS / …` on site pages, `ARTICLE / 00N` on articles only, plus a short caps line), then a `.hero` with a giant `h1`. Add `.tight` for long or three-line headlines.
4. Reuse `.card`, `.rows` and `.status` before writing new CSS. Put page-only CSS in its own file.
5. Fix relative paths for pages in subfolders (`../styles.css`, `../theme.js`).
6. End with the `.footer` and `<script src="theme.js">`.

### New Articles

Copy `articles/article.html`, then update the title, meta, byline, contents links and section ids. Add a row at the top of the `articles.html` list with the next number, tag and date, and update the count in its red card.
