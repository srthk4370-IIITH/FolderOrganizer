def classify(name: str) -> str:
    i = name.find('.')
    filename = name[:i]
    extension = name[:i]

    known_extension_installers = {
    "exe", "msi", "msix", "appx",
    "deb", "rpm", "AppImage", "dmg",
    "pkg", "apk", "snap", "flatpak"
    }

    if extension in known_extension_installers:
        return "Installers"

    known_code_extensions = {
    # C / C++
    "c", "h", "cpp", "cxx", "cc", "hpp", "hxx", "hh",

    # Java / JVM
    "java", "class", "kt", "kts", "scala", "groovy",

    # Python
    "py", "pyw", "pyi", "ipynb",

    # JavaScript / TypeScript
    "js", "jsx", "mjs", "cjs",
    "ts", "tsx", "mts", "cts",

    # Web
    "html", "htm", "css", "scss", "sass", "less",

    # Systems programming
    "rs", "go", "zig", "swift", "m", "mm",

    # .NET
    "cs", "fs", "fsx", "vb",

    # Scripting
    "php", "rb", "pl", "pm", "lua", "r",

    # Shell
    "sh", "bash", "zsh", "fish", "ps1", "bat", "cmd",

    # Functional
    "hs", "lhs", "ml", "mli", "clj", "cljs", "ex", "exs", "erl", "hrl",

    # Other languages
    "dart", "jl", "sol", "sql", "plsql",
    "vue", "svelte", "astro",
    }

    if extension in known_code_extensions:
        return "Code"

    