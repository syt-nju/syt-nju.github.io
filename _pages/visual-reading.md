---
title: "Visualized Reading"
permalink: /visual-reading/
author_profile: true
---

I turn papers and blogs I am actively reading into single-file, self-contained interactive HTML pages. Each entry below opens a standalone visualization; it is my way of forcing myself to restate what I just read in a form that someone else could also navigate.

The exact Cursor agent command I use to produce these pages lives at [blog-to-html](https://github.com/syt-nju/my_cursor/blob/main/.agent/commands/blog-to-html.md).

{% assign entries = site.data.visual_reading.entries | sort: "date" | reverse %}
{% if entries == nil or entries == empty %}
*No entries yet. New visualizations will show up here.*
{% else %}
<ul class="vr-list">
{% for item in entries %}
<li class="vr-item">
  <time class="vr-date" datetime="{{ item.date }}">{{ item.date | date: "%Y-%m-%d" }}</time>
  <div class="vr-main">
    <a class="vr-title" href="{{ '/files/visual-reading/' | append: item.slug | append: '/' | relative_url }}">{{ item.title | escape }}</a>
    {% if item.source_type or item.source_url %}<span class="vr-meta">{% if item.source_type %}<span class="vr-tag">{{ item.source_type }}</span>{% endif %}{% if item.source_url %}<a class="vr-orig" href="{{ item.source_url }}" target="_blank" rel="noopener noreferrer">original &nearr;</a>{% endif %}</span>{% endif %}
  </div>
</li>
{% endfor %}
</ul>
{% endif %}
