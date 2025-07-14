
# Gemini Agent Instructions

This document provides instructions for the Gemini agent on how to interact with and maintain this website.

## About the Website

This is the personal portfolio and blog of Om Agrawal, a Computer Science student at UT Austin. The website showcases his projects, experience, and technical blog posts.

## Adding a New Blog Post

To add a new blog post, follow these steps:

### Step 1: Create the Blog Post File

1.  Create a new HTML file inside the `/blog` directory. The filename should be descriptive and relevant to the blog post title (e.g., `MyNewBlogPost.html`).
2.  Use the following template for the new blog post file. You can also use an existing blog post like `blog/BigramLM.html` as a reference.

### Step 2: Add the Blog Post to the Blog List

1.  Open `blog.html`.
2.  Add a new `<div class="blog-card">` element to the top of the `<div class="blog-list">`.
3.  Update the `href` in the `<a>` tag to point to your new blog file.
4.  Update the `<h3>` with the title of your blog post.
5.  Update the `<p>` with a short description of the blog post.
6.  Update the `<span class="blog-date">` with the current date.

Here is an example of the code to add:

```html
<div class="blog-card">
    <h3><a href="blog/MyNewBlogPost.html">My New Blog Post Title</a></h3>
    <p>A short and engaging description of the new blog post.</p>
    <span class="blog-date">July 14, 2025</span>
</div>
```

### Blog Post Template

Use this template for your new blog post HTML file.

```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Your Blog Post Title - Blog</title>
    <link rel="stylesheet" href="../styles.css">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/5.15.4/css/all.min.css">
</head>
<body>
    <header class="header">
        <div class="navbar">
            <h1 class="logo"><a href="../index.html">Om Agrawal</a></h1>
            <nav class="nav-links">
                <ul>
                    <li><a href="../index.html#top">About Me</a></li>
                    <li><a href="../index.html#projects">Projects</a></li>
                    <li><a href="../index.html#experience">Experience</a></li>
                    <li><a href="../blog.html">Blog</a></li>
                </ul>
            </nav>
            <div class="hamburger">
                <i class="fas fa-bars"></i>
            </div>
        </div>
    </header>
    <section class="section blog-post">

        <h2>Your Blog Post Title</h2>
        <span class="blog-date">July 14, 2025</span>
        <article>
            <p>Start your blog content here.</p>
            
            <!-- How to add images -->
            <img src="../images/your-image.png" alt="Descriptive alt text" class="blog-post-image">

            <!-- How to add code blocks -->
            <pre><code>
// Your code here
function helloWorld() {
    console.log("Hello, World!");
}
            </code></pre>

        </article>
        <a href="../blog.html" class="back-link">&larr; Back to Blog</a>
    </section>
    <footer class="footer">
        &copy; 2025 Om Agrawal. All rights reserved.
    </footer>
    <script src="../script.js"></script>
</body>
</html>
```

### Adding Images

1.  Add the image file to the `/images` directory.
2.  Use the following HTML to embed the image in your blog post:
    ```html
    <img src="../images/your-image.png" alt="Descriptive alt text" class="blog-post-image">
    ```
3.  The `blog-post-image` class will style the image appropriately. It centers the image, gives it rounded corners, and adds a subtle shadow.

### Formatting Code

Use the `<pre>` and `<code>` tags to format code blocks. This will render the code in a monospace font with a light gray background.

```html
<pre><code>
// Your code here
function example() {
    return true;
}
</code></pre>
```
