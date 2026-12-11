import hashlib
from contextlib import ExitStack

def hash(files: dict):
    uni = []
    dup = []

    for file_list in files.values():
        #file_list has files with same size
        if len(file_list) == 1:
            uni.append(file_list[0])
        else:
            hashes : dict[str, str] = {}
            rev_hashes : dict[str, set[str]] = {}
            with ExitStack() as stack:
                path_file = {
                    path: stack.enter_context(open(path, "rb"))
                    for path in file_list
                }

                for path in path_file:
                    hashes[path] = hashlib.sha256()
                
                active = True
                while active:
                    for p, f in path_file.items():
                        rev_hashes.setdefault(hashes[p].hexdigest(), set()).discard(p)
                        chunk = f.read(1024*1024)
                        if not chunk:
                            active = False
                            break
                        hashes[p].update(chunk)
                        rev_hashes.setdefault(hashes[p].hexdigest(), set()).add(p)

                    if not active:
                        break

                    unique = True
                    for k, v in rev_hashes.items():
                        if len(v) > 1:
                            unique = False
                            break
                    
                    if unique:
                        break
            
            for k, v in rev_hashes.items():
                uniq = True
                for paths in v:
                    if uniq:
                        uni.append(paths)
                        uniq = False
                    else:
                        dup.append(paths)
            
    return uni, dup



