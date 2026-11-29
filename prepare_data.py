import zipfile

pairs = []

with zipfile.ZipFile("data/tldr.zip", "r") as zf:

    for name in zf.namelist():

        if (name.startswith("pages/common/") or name.startswith("pages/windows/")) and name.endswith(".md"):
   
            content = zf.read(name).decode("utf-8")
            

            desc = ""
            

            for line in content.splitlines():
                line = line.strip() 
                

                if line.startswith("- ") and line.endswith(":"):
                    desc = line[2:-1]  
                

                elif line.startswith("`") and line.endswith("`") and desc != "":
                    cmd = line[1:-1]  
                    

                    pairs.append(f"<CMD> {desc}\n<RUN> {cmd}\n\n")

                    desc = ""

with open("data/corpus.txt", "w", encoding="utf-8") as f:
    f.write("".join(pairs))

print(f"Extracted {len(pairs)} command pairs!")