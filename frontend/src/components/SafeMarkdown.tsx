import React from 'react';

const SUPERSCRIPTS: Record<string, string> = {
  '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
  '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹',
};

function formatInlineMath(expr: string): string {
  return expr
    .replace(/_\\infty/g, '∞')
    .replace(/\\infty/g, '∞')
    .replace(/\\le\b/g, '≤')
    .replace(/\\ge\b/g, '≥')
    .replace(/\\times\b/g, '×')
    .replace(/\\Delta\b/g, 'Δ')
    .replace(/\\sigma\b/g, 'σ')
    .replace(/\\varepsilon\b|\\epsilon\b/g, 'ε')
    .replace(/\^\{([0-9-]+)\}/g, (_, exp: string) =>
      exp.split('').map((ch) => SUPERSCRIPTS[ch] ?? ch).join(''),
    )
    .replace(/\s+/g, ' ')
    .trim();
}

function renderCodeSpans(text: string): React.ReactNode[] {
  return text.split(/(`[^`]+`)/g).map((seg, i) =>
    seg.startsWith('`') && seg.endsWith('`') && seg.length > 2 ? (
      <code key={i} className="md-code">
        {seg.slice(1, -1)}
      </code>
    ) : (
      <React.Fragment key={i}>{seg}</React.Fragment>
    ),
  );
}

function renderInline(text: string): React.ReactNode[] {
  const cleaned = String(text || '')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/\$([^$\n]+)\$/g, (_, m: string) => formatInlineMath(m));
  const parts = cleaned.split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return <strong key={idx}>{renderCodeSpans(part.slice(2, -2))}</strong>;
    }
    return <React.Fragment key={idx}>{renderCodeSpans(part)}</React.Fragment>;
  });
}

export const SafeMarkdown: React.FC<{ markdown: string; hideEmptyTables?: boolean }> = ({ markdown, hideEmptyTables }) => {
  const blocks: React.ReactNode[] = [];
  let listItems: string[] = [];
  let quoteLines: string[] = [];
  let tableRows: string[][] = [];
  let keySeq = 0;

  const flushList = () => {
    if (!listItems.length) return;
    const items = listItems;
    listItems = [];
    blocks.push(
      <ul key={`ul-${keySeq++}`}>
        {items.map((item, i) => (
          <li key={i}>{renderInline(item)}</li>
        ))}
      </ul>,
    );
  };

  const flushQuote = () => {
    if (!quoteLines.length) return;
    const lines = quoteLines;
    quoteLines = [];
    blocks.push(
      <blockquote key={`bq-${keySeq++}`} className="md-quote">
        {lines.map((ln, i) => (
          <p key={i}>{renderInline(ln)}</p>
        ))}
      </blockquote>,
    );
  };

  const flushTable = () => {
    if (!tableRows.length) return;
    const rows = tableRows;
    tableRows = [];
    const header = rows[0];
    const body = rows.slice(1).filter((r) => !r.every((c) => /^[-:\s]+$/.test(c)));
    if (hideEmptyTables && !body.length) return;
    blocks.push(
      <div key={`tbl-${keySeq++}`} className="table-scroll">
        <table className="compare-table">
          <thead>
            <tr>
              {header.map((c, i) => (
                <th key={i}>{renderInline(c)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {body.map((r, ri) => (
              <tr key={ri}>
                {r.map((c, ci) => (
                  <td key={ci}>{renderInline(c)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>,
    );
  };

  for (const raw of String(markdown || '').split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) {
      flushList();
      flushQuote();
      flushTable();
      continue;
    }
    if (line.startsWith('|') && line.endsWith('|') && line.length > 2) {
      flushList();
      flushQuote();
      tableRows.push(
        line
          .slice(1, -1)
          .split('|')
          .map((x) => x.trim()),
      );
      continue;
    }
    flushTable();
    if (line.startsWith('#### ')) {
      flushList();
      flushQuote();
      blocks.push(
        <h5 key={`h5-${keySeq++}`} className="md-h4">
          {renderInline(line.slice(5))}
        </h5>,
      );
    } else if (line.startsWith('### ')) {
      flushList();
      flushQuote();
      blocks.push(
        <h4 key={`h4-${keySeq++}`} className="md-h3">
          {renderInline(line.slice(4))}
        </h4>,
      );
    } else if (line.startsWith('## ')) {
      flushList();
      flushQuote();
      blocks.push(
        <h3 key={`h3-${keySeq++}`} className="md-h2">
          {renderInline(line.slice(3))}
        </h3>,
      );
    } else if (line.startsWith('# ')) {
      flushList();
      flushQuote();
      blocks.push(
        <h3 key={`h1-${keySeq++}`} className="md-h1">
          {renderInline(line.slice(2))}
        </h3>,
      );
    } else if (line.startsWith('> ')) {
      flushList();
      quoteLines.push(line.slice(2));
    } else if (/^([-*•]|\d+\.)\s+/.test(line)) {
      flushQuote();
      listItems.push(line.replace(/^([-*•]|\d+\.)\s+/, ''));
    } else {
      flushList();
      flushQuote();
      blocks.push(<p key={`p-${keySeq++}`}>{renderInline(line)}</p>);
    }
  }
  flushList();
  flushQuote();
  flushTable();

  return <div className="llm-report-prose">{blocks}</div>;
};
