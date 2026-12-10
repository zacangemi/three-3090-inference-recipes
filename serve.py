"""Launch a recorded recipe using externally supplied weights and an appropriate llama-server build."""
import argparse
import json
import os
from pathlib import Path
import shlex

recipes = Path(__file__).with_name('recipes')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('recipe', choices=sorted(p.stem for p in recipes.glob('*.json')))
parser.add_argument('--print', action='store_true', help='display the invocation without loading weights')
parser.add_argument('--port', type=int, default=8080)
args = parser.parse_args()
if not 1 <= args.port <= 65535:
    parser.error('port must be between 1 and 65535')
recipe = json.loads((recipes / (args.recipe + '.json')).read_text())
command = [os.getenv('LLAMA_SERVER', 'llama-server')]
for word in recipe['arguments']:
    if word.startswith('$'):
        name = word[1:]
        path = os.getenv(name)
        if not args.print and (not path or not Path(path).is_file()):
            parser.error(f'set {name} to the local path of {recipe["model_files"][name]}')
        word = path or recipe['model_files'][name]
    command.append(word)
command.extend(['--host','127.0.0.1','--port',str(args.port),'--threads','16','--threads-batch','16'])
if args.print:
    print(shlex.join(command))
else:
    os.execvp(command[0], command)
