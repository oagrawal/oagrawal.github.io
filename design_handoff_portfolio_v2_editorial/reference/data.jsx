// Shared portfolio data — one source of truth for all 5 variations.

const PROFILE = {
  name: "Om Agrawal",
  short: "Om",
  tagline: "CS student at UT Austin. I build things end-to-end and write about it.",
  longBio: "I'm a Computer Science student at UT Austin. I build things end-to-end — model acceleration, agent infra, LLMs from scratch — and write about it as I go.",
  email: "omagrawal@utexas.edu",
  github: "https://github.com/oagrawal",
  linkedin: "https://www.linkedin.com/in/omagr",
  photo: "profile.jpg",
  location: "Austin, TX",
};

const PROJECTS = [
  {
    id: "gpt2",
    title: "Reproducing GPT-2 on 4× A100s",
    blurb: "Full reproduction of 124M GPT-2 from scratch — bfloat16, torch.compile, FlashAttention, DDP. Trained on FineWeb-Edu 10B; beats the reference eval score on HellaSwag.",
    short: "Trained 124M GPT-2 from scratch across 4 A100s. Beats reference eval.",
    tags: ["PyTorch", "Transformers", "DDP", "FlashAttention"],
    award: "blog post",
    img: "images/nn.png",
    href: "blog/GPT2.html",
    year: "2026",
  },
  {
    id: "arbor",
    title: "Arbor",
    blurb: "A Git-like chat session manager for coding agents. Open-source MCP server + a modified mini-swe-agent for benchmarking.",
    short: "Git-like session control for coding agents. MCP server.",
    tags: ["Python", "MCP", "SWE-Agent"],
    award: "research paper",
    img: "images/arbor.png",
    href: "https://github.com/oagrawal/Arbor_MCP",
    year: "2025",
  },
  {
    id: "llmstack",
    title: "LLM Stack from First Principles",
    blurb: "Worked through Karpathy's Zero to Hero — autograd engine, MLP, batchnorm, WaveNet, char-level transformer, BPE, GPT-2. Wrote a technical blog covering each.",
    short: "Built the LLM stack from autograd → GPT-2. Documented in a blog.",
    tags: ["PyTorch", "Neural Nets", "Transformers"],
    award: "blog series",
    img: "images/nn.png",
    href: "blog.html",
    year: "2025",
  },
  {
    id: "cornucopia",
    title: "Cornucopia",
    blurb: "AI-powered fridge inventory tracker that reduces food waste and suggests recipes from CV-detected items.",
    short: "AI fridge inventory + recipes. 1st place + Best GenAI, Techathon 2025.",
    tags: ["Python", "Gemini", "ESP32", "PostgreSQL"],
    award: "1st place + Best GenAI, IEEE UT Techathon 2025",
    img: "images/cornocopia.png",
    href: "https://github.com/oagrawal/Cornucopia",
    year: "2025",
  },
  {
    id: "webserver",
    title: "Lock-Free Web Server",
    blurb: "Multithreaded lock-free web server in Rust.",
    short: "Multithreaded lock-free web server in Rust.",
    tags: ["Rust"],
    img: "images/webserver.png",
    href: "https://github.com/oagrawal/webserver/tree/main",
    year: "2024",
  },
  {
    id: "barneshut",
    title: "Barnes-Hut N-Body",
    blurb: "Efficient N-body simulation with the Barnes-Hut algorithm in C++/MPI.",
    short: "N-body sim in C++/MPI.",
    tags: ["C++", "MPI"],
    href: "https://omagrawal.tech/Barnes-Hut/",
    year: "2024",
  },
  {
    id: "kmeans",
    title: "K-means on GPU",
    blurb: "GPU-accelerated K-means clustering in CUDA.",
    short: "GPU K-means in CUDA.",
    tags: ["C++", "CUDA"],
    href: "https://omagrawal.tech/Kmeans_GPU/",
    year: "2024",
  },
  {
    id: "lora",
    title: "LoRA Fine-Tuning",
    blurb: "PEFT of TinyLlama via LoRA adapters into MLP layers — studied training latency vs. rank.",
    short: "LoRA on TinyLlama. Studied latency vs. rank.",
    tags: ["PyTorch", "PEFT"],
    href: "https://github.com/oagrawal/lora",
    year: "2024",
  },
  {
    id: "awq",
    title: "Activation-Aware Quantization",
    blurb: "Quantized OPT-1.3B to 3 bits while protecting top 1% salient weights via hardware-friendly scaling.",
    short: "OPT-1.3B → 3-bit, salient-weight protected.",
    tags: ["PyTorch", "Quantization"],
    href: "https://github.com/oagrawal/awq",
    year: "2024",
  },
];

const EXPERIENCE = [
  {
    org: "Anduril",
    role: "Incoming Software Engineering Intern",
    period: "Summer 2026",
    bullets: [],
    logo: "images/Anduril.png",
    highlight: true,
  },
  {
    org: "UT Networked Systems Research",
    role: "Student Researcher",
    period: "2025 — present",
    bullets: [
      "Designing a caching mechanism to speed up inference for video-generation diffusion models.",
      "Working with postdoc Saurabh Agarwal and Prof. Aditya Akella.",
    ],
    logo: "images/UT-logo.png",
  },
  {
    org: "ForeFlight",
    role: "Software Engineering Intern",
    period: "Summer 2025",
    bullets: [
      "Built a multithreaded Rust UDP client to unify networking across ~50 hardware devices, replacing disparate protocols with a single scalable solution.",
    ],
    logo: "images/foreflight.png",
  },
  {
    org: "Federal Aviation Administration",
    role: "Intern, Office of Senior Technical Experts",
    period: "Summer 2024",
    bullets: [
      "Built an algorithm over 50M ADS-B datapoints to detect aircraft GPS \"jumps\".",
      "Shipped a flight-track viewer in Kepler.gl + Streamlit; presented to FAA leadership.",
    ],
    logo: "images/faa_seal.png",
  },
  {
    org: "UT Austin CS",
    role: "Course Assistant — Discrete Mathematics",
    period: "2024",
    bullets: [
      "Led discussion sections on prop logic, proof techniques, graph theory, asymptotics.",
    ],
    logo: "images/UT-logo.png",
  },
];

const BLOG_POSTS = [
  { title: "Reproducing GPT-2 on 4 A100 GPUs", date: "Mar 20, 2026" },
  { title: "Tokenization", date: "Feb 21, 2026" },
  { title: "Building GPT", date: "Feb 19, 2026" },
  { title: "WaveNet-Inspired MLP", date: "Aug 28, 2025" },
  { title: "Backprop on Tensors", date: "Aug 18, 2025" },
  { title: "Batch Normalization", date: "Jul 22, 2025" },
];

window.PORTFOLIO = { PROFILE, PROJECTS, EXPERIENCE, BLOG_POSTS };
