---
# Feel free to add content and custom Front Matter to this file.
# To modify the layout, see https://jekyllrb.com/docs/themes/#overriding-theme-defaults

layout: home
---

<div style="display: flex; flex-direction: column; align-items: center; text-align: center; margin-bottom: 20px">
  <img src="/images/om_image.jpg" alt="Om Image" style="max-width: 40%; border-radius: 50%;" class="centered-image circle-image">
</div>

<center>

Hey👋 I'm Om

<br><br>

I'm a junior studying CS at UT Austin, passionate about all things machine learning, low-latency algorithms, entrepreneurship, and software engineering. Feel free to reach out!

<br>
<br>

<a href="https://www.linkedin.com/in/{{ site.linkedin_username| cgi_escape | escape }}"><svg class="svg-icon"><use xlink:href="{{ '/assets/minima-social-icons.svg#linkedin' | relative_url }}"></use></svg></a>
<a href="https://github.com/{{ site.github_username| cgi_escape | escape }}"><svg class="svg-icon"><use xlink:href="{{ '/assets/minima-social-icons.svg#github' | relative_url }}"></use></svg></a>

<br>
<br>
<br>
<br>

<strong style="font-size: 24px;">Skills</strong></center>
<br>

{% include mycomponent.html %}

<br>
<br>
<br>
<br>

<center><strong style="font-size: 24px;">Certifications</strong></center>
<br>

{% include card.html %}
