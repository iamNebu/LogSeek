# LogSeek 🔍

**LogSeek** is a fast, lightweight log parsing, searching, and analysis utility designed to help developers and system administrators quickly pinpoint errors, trace events, and extract insights from massive log files.

---

## ✨ Features

* **Blazing Fast Search:** Quickly filter through gigabytes of log files using plain text or Regular Expressions (Regex).
* **Multi-Format Support:** Works seamlessly with standard `.log` files, JSON logs, Apache/Nginx access logs, and syslog formats.
* **Smart Highlighting:** Color-coded severity levels (`INFO`, `WARN`, `ERROR`) for instant visual scanning.
* **Time-Range Filtering:** Narrow down logs to specific timestamps or relative time windows.
* **Real-Time Tailing:** Monitor live log streams in real time with instant filtering.
* **Export Results:** Save filtered outputs to `.txt`, `.json`, or `.csv` for easy sharing and reporting.

---

## 🚀 Getting Started

### Prerequisites

Make sure you have the following installed on your system:

* [Git](https://git-scm.com/)
* python 3+

### Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/yourusername/LogSeek.git
   cd LogSeek
   ```

---

## 💻 Usage

Here are a few quick examples of how to use **LogSeek**:

### Basic Search

Search for a specific keyword in a log file:

```bash
logseek "Connection refused" /var/log/syslog
```

### Regex & Severity Filtering

Find all `ERROR` entries matching a specific pattern:

```bash
logseek --level ERROR --regex "user_id=[0-9]+" app.log
```

### Live Tail Mode

Watch a log file in real time and filter for warnings or errors:

```bash
logseek --tail --level WARN,ERROR /var/log/nginx/error.log
```

---

## ⚙️ Configuration

You can customize LogSeek's default behavior by creating a `.logseekrc` or `config.json` file in your root directory:

```json
{
  "default_level": "INFO",
  "color_output": true,
  "timestamp_format": "YYYY-MM-DD HH:mm:ss"
}
```

---

## 🤝 Contributing

Contributions are always welcome! If you have ideas for new features, optimizations, or bug fixes:

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
