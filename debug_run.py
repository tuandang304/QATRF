import sys
import traceback
sys.path.insert(0, 'experiments')
import run_all

try:
    # Overwrite sys.argv
    sys.argv = ['run_all.py', '--max-samples', '1']
    run_all.main()
except Exception as e:
    with open('clean_tb.txt', 'w') as f:
        traceback.print_exc(file=f)
