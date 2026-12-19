from q4_text_orth_fit import fit
from q4_text_orth_eval import evaluate,models
if __name__=='__main__':
    fit(('strict_streams',))
    evaluate(models())
