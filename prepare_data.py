import zipfile

with zipfile.ZipFile("data/tldr.zip","r") as zf:
    
    print(zf.namelist()[:5])
    
    print(zf.read("pages/common/git-commit.md").decode("utf-8"))
    

