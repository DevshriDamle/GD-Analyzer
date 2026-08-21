"""PDF reports, returned as bytes.

Rewritten onto Platypus flowables. The old canvas-based version decremented a `y`
cursor with no page breaks, so any report longer than one page silently lost its
tail, and long strings ran off the right edge. Flowables paginate and wrap on
their own.

Returning bytes (rather than writing report_{speaker}.pdf to a shared directory)
also removes the filename collision between concurrent users, which would have
been immediate on a shared Space.
"""

from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (ListFlowable, ListItem, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ACCENT = colors.HexColor('#1e3a8a')
MUTED = colors.HexColor('#475569')

SCORE_LABELS = [
    ('relevance', 'Relevance to Topic'),
    ('contribution', 'Contribution Quality'),
    ('clarity', 'Communication Clarity'),
    ('teamwork', 'Teamwork'),
    ('leadership', 'Leadership Potential'),
    ('domain_depth', 'Domain Knowledge'),
]


def _styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        'title': ParagraphStyle('title', parent=base['Title'], fontSize=18,
                                textColor=ACCENT, spaceAfter=4),
        'subtitle': ParagraphStyle('subtitle', parent=base['Normal'], fontSize=9,
                                   textColor=MUTED, spaceAfter=14),
        'h2': ParagraphStyle('h2', parent=base['Heading2'], fontSize=12,
                             textColor=ACCENT, spaceBefore=12, spaceAfter=6),
        'body': ParagraphStyle('body', parent=base['Normal'], fontSize=10,
                               leading=14, alignment=TA_LEFT),
        'bullet': ParagraphStyle('bullet', parent=base['Normal'], fontSize=10,
                                 leading=14),
    }


def _doc(buffer: BytesIO, title: str) -> SimpleDocTemplate:
    return SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=20 * mm, rightMargin=20 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm,
        title=title, author='GD Analyzer',
    )


def _header(story: List[Any], st: Dict[str, ParagraphStyle], title: str) -> None:
    story.append(Paragraph(title, st['title']))
    story.append(Paragraph(
        f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}", st['subtitle']))


def _bullets(story: List[Any], st: Dict[str, ParagraphStyle],
             heading: str, items: List[str], empty: str) -> None:
    story.append(Paragraph(heading, st['h2']))
    items = [str(i) for i in (items or []) if str(i).strip()]
    if not items:
        story.append(Paragraph(empty, st['body']))
        return
    story.append(ListFlowable(
        [ListItem(Paragraph(i, st['bullet']), leftIndent=12) for i in items],
        bulletType='bullet', start='circle', leftIndent=14,
    ))


def _score_table(scores: Dict[str, Any]) -> Table:
    rows = [['Criterion', 'Score']]
    for key, label in SCORE_LABELS:
        rows.append([label, f'{scores.get(key, 0)}/10'])

    table = Table(rows, colWidths=[110 * mm, 30 * mm], hAlign='LEFT')
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), ACCENT),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('ALIGN', (1, 0), (1, -1), 'CENTER'),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f1f5f9')]),
        ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#cbd5e1')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    return table


def individual_pdf(analysis: Dict[str, Any]) -> bytes:
    buffer = BytesIO()
    st = _styles()
    story: List[Any] = []

    speaker = analysis.get('speaker', 'Unknown')
    _header(story, st, f'Individual Performance Report — {speaker}')

    story.append(Paragraph(
        f"<b>Topic:</b> {analysis.get('topic', 'N/A')}<br/>"
        f"<b>Speaking time:</b> {analysis.get('speaking_time_sec', 0):.1f} seconds",
        st['body']))

    story.append(Paragraph('Performance Scores', st['h2']))
    story.append(_score_table(analysis.get('scores') or {}))

    _bullets(story, st, 'Ideas Proposed',
             analysis.get('ideas_proposed'), 'No distinct ideas recorded.')
    _bullets(story, st, 'Examples & Evidence',
             analysis.get('examples_evidence'), 'No supporting evidence cited.')
    _bullets(story, st, 'Strengths',
             analysis.get('strengths'), 'No specific strengths identified.')
    _bullets(story, st, 'Areas for Improvement',
             analysis.get('improvements'), 'No specific improvements identified.')
    _bullets(story, st, 'Action Items',
             analysis.get('action_items'), 'No action items suggested.')

    story.append(Paragraph('HR Recommendation', st['h2']))
    story.append(Paragraph(
        str(analysis.get('hr_recommendation', 'No recommendation available.')), st['body']))

    story.append(Paragraph('Summary', st['h2']))
    story.append(Paragraph(str(analysis.get('summary', 'No summary available.')), st['body']))

    _doc(buffer, f'GD Report - {speaker}').build(story)
    return buffer.getvalue()


def group_pdf(group: Dict[str, Any], individuals: List[Dict[str, Any]] = None) -> bytes:
    buffer = BytesIO()
    st = _styles()
    story: List[Any] = []
    group = group or {}

    _header(story, st, 'Group Discussion Analysis Report')

    story.append(Paragraph(
        f"<b>Topic:</b> {group.get('topic', 'N/A')}<br/>"
        f"<b>Discussion flow:</b> {group.get('discussion_flow', 'N/A')}<br/>"
        f"<b>Collaboration score:</b> {group.get('collaboration_score', 'N/A')}/10<br/>"
        f"<b>Most active:</b> {group.get('most_active', 'N/A')}",
        st['body']))

    _bullets(story, st, 'Key Themes', group.get('key_themes'), 'No themes identified.')

    story.append(Paragraph('Participation', st['h2']))
    participation = group.get('participation_summary') or []
    if participation:
        rows = [['Speaker', 'Speaking time', 'Key ideas']]
        for p in participation:
            ideas = ', '.join(str(i) for i in (p.get('ideas') or [])[:3]) or '—'
            rows.append([
                str(p.get('speaker', '—')),
                f"{float(p.get('speaking_time_sec', 0) or 0):.1f}s",
                Paragraph(ideas, st['bullet']),
            ])
        table = Table(rows, colWidths=[32 * mm, 28 * mm, 110 * mm], hAlign='LEFT')
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), ACCENT),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#cbd5e1')),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ]))
        story.append(table)
    else:
        story.append(Paragraph('No participation data available.', st['body']))

    story.append(Paragraph('Leadership', st['h2']))
    leadership = group.get('leadership') or []
    if leadership:
        for lead in leadership:
            evidence = ', '.join(str(e) for e in (lead.get('evidence') or [])) or 'no evidence cited'
            story.append(Paragraph(
                f"<b>{lead.get('speaker', 'Unknown')}</b>: {evidence}", st['body']))
    else:
        story.append(Paragraph('No clear leadership patterns identified.', st['body']))

    story.append(Paragraph('Subject Matter Experts', st['h2']))
    experts = group.get('subject_matter_experts') or []
    if experts:
        for ex in experts:
            evidence = ', '.join(str(e) for e in (ex.get('evidence') or [])) or 'no evidence cited'
            story.append(Paragraph(
                f"<b>{ex.get('speaker', 'Unknown')}</b> — {ex.get('area', 'general')}: {evidence}",
                st['body']))
    else:
        story.append(Paragraph('No specific expertise identified.', st['body']))

    _bullets(story, st, 'Conflicts & Disagreements',
             group.get('conflicts'), 'No significant conflicts identified.')
    _bullets(story, st, 'Actionable Feedback',
             group.get('actionable_feedback'), 'No feedback recorded.')
    _bullets(story, st, 'HR Recommendations',
             group.get('hr_recommendations'), 'No recommendations available.')

    story.append(Paragraph('Overall Summary', st['h2']))
    story.append(Paragraph(str(group.get('summary', 'No summary available.')), st['body']))

    if individuals:
        story.append(PageBreak())
        story.append(Paragraph('Per-Speaker Scores', st['h2']))
        rows = [['Speaker'] + [label for _, label in SCORE_LABELS]]
        for a in individuals:
            scores = a.get('scores') or {}
            rows.append([a.get('speaker', '—')] + [str(scores.get(k, 0)) for k, _ in SCORE_LABELS])
        table = Table(rows, hAlign='LEFT')
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), ACCENT),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 7),
            ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
            ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#cbd5e1')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f1f5f9')]),
        ]))
        story.append(table)

    _doc(buffer, 'GD Group Report').build(story)
    return buffer.getvalue()


def transcript_pdf(topic: str, utterances: List[Dict[str, Any]]) -> bytes:
    """Speaker-attributed transcript, so attribution quality can be eyeballed."""
    buffer = BytesIO()
    st = _styles()
    story: List[Any] = []

    _header(story, st, 'Speaker-Attributed Transcript')
    story.append(Paragraph(f'<b>Topic:</b> {topic}', st['body']))
    story.append(Spacer(1, 6))

    for u in utterances:
        story.append(Paragraph(
            f"<b>{u['speaker']}</b> "
            f"<font size=8 color='#64748b'>[{u['start']:.1f}s – {u['end']:.1f}s]</font><br/>"
            f"{u['text']}",
            st['body']))
        story.append(Spacer(1, 5))

    _doc(buffer, 'GD Transcript').build(story)
    return buffer.getvalue()
