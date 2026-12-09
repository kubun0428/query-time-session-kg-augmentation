from __future__ import annotations

import streamlit as st

_HTML = """
<div class="murmuration-shell">
  <div class="murmuration-toolbar" aria-label="Graph controls">
    <button type="button" data-action="zoom-in" title="Zoom in">＋</button>
    <button type="button" data-action="zoom-out" title="Zoom out">−</button>
    <button type="button" data-action="fit" title="Fit view: reset zoom and pan only" aria-label="Fit view: reset zoom and pan only">⌂</button>
    <button type="button" data-action="reset" title="Reset positions: restore zoom, pan, and dragged nodes" aria-label="Reset positions: restore zoom, pan, and dragged nodes">↺</button>
  </div>
  <div class="murmuration-help">Zoom, pan, and drag nodes. Select a node or edge to inspect its provenance below.</div>
  <svg class="murmuration-canvas" role="img" aria-label="Evidence-backed RDF relationship graph"></svg>
</div>
"""

_CSS = """
.murmuration-shell { font-family: var(--st-font); position: relative; width: 100%; }
.murmuration-toolbar { position: absolute; z-index: 2; display: flex; gap: .35rem; top: 2.55rem; left: .75rem; }
.murmuration-toolbar button { align-items: center; background: var(--st-secondary-background-color); border: 1px solid color-mix(in srgb, var(--st-text-color) 20%, transparent); border-radius: .5rem; color: var(--st-text-color); cursor: pointer; display: inline-flex; font-size: 1rem; height: 2rem; justify-content: center; padding: 0; width: 2rem; }
.murmuration-toolbar button:hover { border-color: var(--st-primary-color); color: var(--st-primary-color); }
.murmuration-help { color: var(--st-text-color); font-size: .86rem; margin-bottom: .45rem; opacity: .78; }
.murmuration-canvas { background: var(--st-secondary-background-color); border: 1px solid color-mix(in srgb, var(--st-text-color) 16%, transparent); border-radius: 12px; cursor: grab; min-height: 560px; touch-action: none; width: 100%; }
.murmuration-canvas:active { cursor: grabbing; }
.m-link { cursor: pointer; fill: none; stroke: color-mix(in srgb, var(--st-text-color) 30%, transparent); stroke-width: 1.25; }
.m-link:hover, .m-link.selected { stroke: var(--st-primary-color); stroke-width: 2; }
.m-link.path-highlight { stroke: var(--st-primary-color); stroke-width: 2; }
.m-link.path-highlight.selected { stroke-width: 2.5; }
.m-node { cursor: grab; }
.m-node circle { stroke: var(--st-background-color); stroke-width: 3; }
.m-node:hover circle, .m-node.selected circle { stroke: var(--st-primary-color); stroke-width: 3; }
.m-node text { fill: var(--st-text-color); font-size: 12px; pointer-events: none; stroke: var(--st-secondary-background-color); stroke-width: 4px; paint-order: stroke; text-anchor: middle; }
.m-predicate { fill: var(--st-text-color); font-size: 10px; opacity: 0; pointer-events: none; stroke: var(--st-secondary-background-color); stroke-width: 3px; paint-order: stroke; text-anchor: middle; transition: opacity .12s ease; }
.m-link:hover + .m-predicate, .m-link.selected + .m-predicate { opacity: .78; }
"""

_JS = r"""
export default function(component) {
  const { data, parentElement, setTriggerValue } = component;
  const svg = parentElement.querySelector('.murmuration-canvas');
  const controls = parentElement.querySelector('.murmuration-toolbar');
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  const nodes = (data && data.nodes) || [];
  const links = (data && data.links) || [];
  const selectedIds = new Set((data && data.selected_ids) || []);
  const highlightedClaimIds = new Set((data && data.highlighted_claim_ids) || []);
  const width = Math.max(720, svg.clientWidth || 720);
  const height = 560;
  const ns = 'http://www.w3.org/2000/svg';
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);

  const colorFor = kind => {
    const value = String(kind || 'entity').toLowerCase();
    if (value.includes('disease')) return '#9f1239';
    if (value.includes('drug') || value.includes('medicine')) return '#047857';
    if (value.includes('person')) return '#1f3a5f';
    if (value.includes('place') || value.includes('city') || value.includes('country')) return '#4d6682';
    if (value.includes('date') || value.includes('time')) return '#7c3aed';
    return '#64748b';
  };
  const layerFor = kind => {
    const value = String(kind || 'entity').toLowerCase();
    if (value.includes('person') || value.includes('disease')) return 0;
    if (value.includes('place') || value.includes('city') || value.includes('drug')) return 1;
    if (value.includes('wikidata')) return 2;
    if (value.includes('occupation') || value.includes('country')) return 3;
    return 4;
  };
  const layerX = [width * .10, width * .31, width * .53, width * .74, width * .87];
  const positions = new Map();
  const initialPositions = new Map();
  const layers = [[], [], [], [], []];
  nodes.forEach(node => {
    layers[layerFor(node.kind)].push(node);
  });
  layers.forEach((layerNodes, layerIndex) => {
    layerNodes.sort((left, right) => String(left.label).localeCompare(String(right.label)));
    layerNodes.forEach((node, index) => {
      const verticalStep = height / (layerNodes.length + 1);
      const position = {
        x: layerX[layerIndex],
        y: verticalStep * (index + 1)
      };
      positions.set(node.id, { ...position });
      initialPositions.set(node.id, { ...position });
    });
  });

  const defs = document.createElementNS(ns, 'defs');
  const marker = document.createElementNS(ns, 'marker');
  marker.setAttribute('id', 'm-arrow'); marker.setAttribute('viewBox', '0 0 10 10');
  marker.setAttribute('refX', '24'); marker.setAttribute('refY', '5');
  marker.setAttribute('markerWidth', '4.5'); marker.setAttribute('markerHeight', '4.5'); marker.setAttribute('orient', 'auto');
  const arrow = document.createElementNS(ns, 'path');
  arrow.setAttribute('d', 'M 0 0 L 10 5 L 0 10 z'); arrow.setAttribute('fill', 'context-stroke');
  marker.appendChild(arrow); defs.appendChild(marker); svg.appendChild(defs);
  const viewport = document.createElementNS(ns, 'g'); svg.appendChild(viewport);

  const short = value => {
    const tail = String(value).split(/[/#]/).pop() || value;
    return tail.length > 26 ? `${tail.slice(0, 23)}…` : tail;
  };
  const nodeElements = new Map();
  const linkElements = [];
  let selectedElement = null;
  const select = (element, payload) => {
    if (selectedElement) selectedElement.classList.remove('selected');
    selectedElement = element; element.classList.add('selected'); setTriggerValue('selected', payload);
  };
  const updateLink = item => {
    const source = positions.get(item.link.source); const target = positions.get(item.link.target);
    item.line.setAttribute('x1', source.x); item.line.setAttribute('y1', source.y);
    item.line.setAttribute('x2', target.x); item.line.setAttribute('y2', target.y);
    item.label.setAttribute('x', (source.x + target.x) / 2);
    item.label.setAttribute('y', (source.y + target.y) / 2 - 5);
  };
  links.forEach(link => {
    if (!positions.has(link.source) || !positions.has(link.target)) return;
    const line = document.createElementNS(ns, 'line');
    line.setAttribute('class', `m-link${highlightedClaimIds.has(link.claim_id) ? ' path-highlight' : ''}`);
    line.setAttribute('marker-end', 'url(#m-arrow)');
    const linkTitle = document.createElementNS(ns, 'title');
    linkTitle.textContent = short(link.predicate);
    line.appendChild(linkTitle);
    line.addEventListener('click', event => { event.stopPropagation(); select(line, { kind: 'edge', claim_id: link.claim_id }); });
    const label = document.createElementNS(ns, 'text'); label.setAttribute('class', 'm-predicate'); label.textContent = short(link.predicate);
    viewport.appendChild(line); viewport.appendChild(label);
    const item = { link, line, label }; linkElements.push(item); updateLink(item);
  });
  nodes.forEach(node => {
    const position = positions.get(node.id);
    const group = document.createElementNS(ns, 'g');
    group.setAttribute('class', `m-node${selectedIds.has(node.id) ? ' start-node' : ''}`);
    group.setAttribute('transform', `translate(${position.x},${position.y})`);
    const circle = document.createElementNS(ns, 'circle'); circle.setAttribute('r', '10'); circle.setAttribute('fill', colorFor(node.kind));
    const title = document.createElementNS(ns, 'title'); title.textContent = `${node.label} (${node.kind})`; circle.appendChild(title);
    const label = document.createElementNS(ns, 'text'); label.setAttribute('y', '26'); label.textContent = short(node.label);
    group.appendChild(circle); group.appendChild(label); viewport.appendChild(group); nodeElements.set(node.id, group);
    let dragStart = null; let moved = false;
    group.addEventListener('pointerdown', event => { event.stopPropagation(); dragStart = { x: event.clientX, y: event.clientY, position: { ...positions.get(node.id) } }; moved = false; group.setPointerCapture(event.pointerId); });
    group.addEventListener('pointermove', event => {
      if (!dragStart) return; const dx = (event.clientX - dragStart.x) / zoom; const dy = (event.clientY - dragStart.y) / zoom;
      if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
      const next = { x: dragStart.position.x + dx, y: dragStart.position.y + dy }; positions.set(node.id, next);
      group.setAttribute('transform', `translate(${next.x},${next.y})`); linkElements.filter(item => item.link.source === node.id || item.link.target === node.id).forEach(updateLink);
    });
    group.addEventListener('pointerup', event => { if (!dragStart) return; if (!moved) select(group, { kind: 'node', id: node.id }); dragStart = null; group.releasePointerCapture(event.pointerId); });
  });

  let zoom = 1; let panX = 0; let panY = 0; let canvasDrag = null;
  const applyView = () => viewport.setAttribute('transform', `translate(${panX},${panY}) scale(${zoom})`);
  const resetPositions = () => { nodes.forEach(node => { const next = { ...initialPositions.get(node.id) }; positions.set(node.id, next); nodeElements.get(node.id).setAttribute('transform', `translate(${next.x},${next.y})`); }); linkElements.forEach(updateLink); };
  controls.querySelector('[data-action="zoom-in"]').onclick = () => { zoom = Math.min(2.2, zoom + .15); applyView(); };
  controls.querySelector('[data-action="zoom-out"]').onclick = () => { zoom = Math.max(.55, zoom - .15); applyView(); };
  controls.querySelector('[data-action="fit"]').onclick = () => { zoom = 1; panX = 0; panY = 0; applyView(); };
  controls.querySelector('[data-action="reset"]').onclick = () => { zoom = 1; panX = 0; panY = 0; resetPositions(); applyView(); };
  svg.addEventListener('wheel', event => { event.preventDefault(); zoom = Math.max(.55, Math.min(2.2, zoom + (event.deltaY < 0 ? .1 : -.1))); applyView(); }, { passive: false });
  svg.addEventListener('pointerdown', event => { if (event.target !== svg) return; canvasDrag = { x: event.clientX, y: event.clientY, panX, panY }; svg.setPointerCapture(event.pointerId); });
  svg.addEventListener('pointermove', event => { if (!canvasDrag) return; panX = canvasDrag.panX + event.clientX - canvasDrag.x; panY = canvasDrag.panY + event.clientY - canvasDrag.y; applyView(); });
  svg.addEventListener('pointerup', event => { if (!canvasDrag) return; canvasDrag = null; svg.releasePointerCapture(event.pointerId); });
}
"""

_PATH_EXPLORER = st.components.v2.component(
    "murmuration_story_path_explorer",
    html=_HTML,
    css=_CSS,
    js=_JS,
)


def render_path_explorer(
    nodes: list[dict],
    links: list[dict],
    *,
    selected_ids: list[str],
    highlighted_claim_ids: list[str],
    key: str = "murmuration-path-explorer",
):
    return _PATH_EXPLORER(
        data={
            "nodes": nodes,
            "links": links,
            "selected_ids": selected_ids,
            "highlighted_claim_ids": highlighted_claim_ids,
        },
        key=key,
        height=630,
        on_selected_change=lambda: None,
    )
