// Une image PNG d'un morceau de la page : on le recopie, avec son style, dans un SVG que le navigateur sait dessiner.
// Rien ne part sur le réseau.

/** Le style de la page, sans les règles d'écran qui ne s'appliquent pas en ce moment. */
function styles() {
  const flat = rules => [...rules].flatMap(r => r instanceof CSSMediaRule ? (matchMedia(r.conditionText).matches ? flat(r.cssRules) : []) : [r.cssText]);
  return [...document.styleSheets].flatMap(s => flat(s.cssRules)).join("\n");
}

/** Copie fidèle : le contenu des champs n'est pas dans le HTML, il faut le recopier. */
export function twin(e) {
  const copy = e.cloneNode(true), from = [e, ...e.querySelectorAll("*")], to = [copy, ...copy.querySelectorAll("*")];
  from.forEach((a, i) => {
    const b = to[i];
    if (a.tagName === "INPUT") { b.setAttribute("value", a.value); b.toggleAttribute("checked", a.checked); }
    if (a.tagName === "SELECT") [...b.options].forEach((o, k) => o.toggleAttribute("selected", k === a.selectedIndex));
  });
  return copy;
}

/** `box` : un élément hors de la page, dessiné sur `width` × `height` pixels. */
export async function draw(box, width, height, scale) {
  const { font, color } = getComputedStyle(document.body), holder = document.createElement("div"), css = document.createElement("style");
  css.textContent = styles();
  holder.append(css, box);
  Object.assign(holder.style, { font, color, width: width + "px", height: height + "px", overflow: "hidden", position: "relative" });
  const inner = new XMLSerializer().serializeToString(holder);
  const img = new Image();
  img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><foreignObject width="100%" height="100%">${inner}</foreignObject></svg>`);
  await img.decode();
  const sheet = document.createElement("canvas");
  sheet.width = Math.round(width * scale); sheet.height = Math.round(height * scale);
  const pen = sheet.getContext("2d");
  pen.fillStyle = getComputedStyle(document.body).backgroundColor; pen.fillRect(0, 0, sheet.width, sheet.height);
  pen.drawImage(img, 0, 0, sheet.width, sheet.height);
  return new Promise((ok, no) => sheet.toBlob(b => b ? ok(b) : no(new Error("image vide")), "image/png"));
}

/** Au téléphone, la feuille de partage (galerie, message…) ; ailleurs, un téléchargement. */
export async function give(blob, name, phone) {
  const file = new File([blob], name, { type: "image/png" });
  if (phone && navigator.canShare?.({ files: [file] })) {
    try { return await navigator.share({ files: [file] }); }
    catch (e) { if (e.name === "AbortError") return; }
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
