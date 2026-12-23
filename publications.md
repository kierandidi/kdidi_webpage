---
layout: welcome
title: Publications
---

<div class="publication-summary">
  <p><strong>2,294</strong> citations <span>·</span> h-index <strong>20</strong> <span>·</span> <a href="https://scholar.google.com/citations?user=KxQAWKQAAAAJ&amp;hl=en">Google Scholar</a> <time datetime="2026-12-23">23 December 2026</time></p>
  <p><a href="{{ '/assets/Publication_List_Kieran_Didi.pdf' | relative_url }}">Publication list (PDF)</a> <span>·</span> <a href="{{ '/assets/CV_Kieran_Didi.pdf' | relative_url }}">CV (PDF)</a></p>
</div>

{% assign publication_groups = site.data.resume.publications | group_by: 'category' %}
<nav class="publication-contents" aria-label="On this page">
  <strong>On this page</strong>
  <ul>
    {% for group in publication_groups %}
    <li><a href="#{{ group.name | slugify }}">{{ group.name | escape }}</a></li>
    {% endfor %}
    <li><a href="#selected-talks-and-presentations">Talks and presentations</a></li>
    <li><a href="#reviewing">Reviewing</a></li>
    <li><a href="#teaching">Teaching</a></li>
  </ul>
</nav>

\* Equal contribution.

{% include publication-list.html %}

## Selected Talks and Presentations

{% for item in site.data.resume.presentations %}- {{ item }}
{% endfor %}

## Reviewing

I have completed at least 34 peer reviews, including 31 conference and workshop submissions and three journal manuscripts.

- **Journals** · Nature Biotechnology, Nature Communications, and GENETICS.
- **Conferences** · AAAI 2027, ICML 2026, ICLR 2026, NeurIPS 2026 Evaluations and Datasets, and NeurIPS 2025 Datasets and Benchmarks.
- **Workshops and symposia** · ICLR GEM (2024, 2026), ICML GenBio 2025, ICML CompBio 2023, NeurIPS AI4Science 2023, NeurIPS GenBio 2023, and MoML at MIT 2023.

## Teaching

{% for item in site.data.resume.teaching %}- {{ item }}
{% endfor %}
