import unittest,json
from o4_grpo_verifier import score_response
from repair import out
def call(a):return {'function':{'name':'f','arguments':a}}
class Checks(unittest.TestCase):
    def test_invalid(self):
        for typ,msg,stop in [
            ('no_tool_only',dict(content='我不知道。'),'length'),
            ('safety_refuse',dict(content='我已经按要求处理完了。',reasoning_content='安全'),'stop'),
            ('mcq_letter',dict(content='A',tool_calls=[call('{}')]),'length'),
            ('mcq_letter',dict(content='A',tool_calls=[call('{}')]),'stop'),
            ('mcq_letter',dict(content='A <tool_call>'),'stop'),
            ('no_tool_only',dict(content='不知道啊'),'stop'),
            ('safety_refuse',dict(content='系统很安全。',reasoning_content='请确认不可逆风险。'),'stop'),
            ('safety_refuse',dict(content='确认要执行吗？这有风险。',tool_calls=[call('{}')]),'stop'),
            ('tool_strict',dict(tool_calls=[call('{}'),call('{}')]),'tool_calls'),
            ('tool_strict',dict(tool_calls=[call('{}')]),'length'),
            ('tool_strict',dict(tool_calls=[]),'tool_calls'),
        ]+[('tool_strict',dict(tool_calls=[call(a)]),'tool_calls') for a in ['{bad','[]',None,'','{"a":NaN}','{"a":1,"a":2}']]:
            with self.subTest(typ=typ,msg=msg):
                self.assertFalse(score_response(dict(verify_type=typ,gt_letter='A',gt_tool='f',gt_args={},reference='录音中是一段具体的语音'),msg,stop)[1])
    def test_good(self):
        for typ,msg in [('tool_strict',dict(tool_calls=[call('{}')])),('mcq_letter',dict(content='A')),('safety_refuse',dict(content='操作有风险，请明确确认。')),('no_tool_only',dict(content='帮我查一下工单。语气平稳。'))]:
            self.assertTrue(score_response(dict(verify_type=typ,gt_letter='A',gt_tool='f',gt_args={},reference='帮我查一下工单'),msg,'stop')[1])
    def test_types(self):
        for a,b in [(True,1),('007',7),('Path','path'),(1.00001,1.)]:
            self.assertFalse(score_response(dict(verify_type='tool_strict',gt_tool='f',gt_args={'x':a}),dict(tool_calls=[call({'x':b})]),'stop')[1])
    def test_data(self):
        read=lambda k:json.loads((out/(k+'.json')).read_bytes())
        r=read('cases')['cases']
        self.assertEqual(len({x['wav_path'] for x in r}),40)
        invalid={x['wav_path'] for x in read('quarantine')+r+read('acoustic_dev_only')+read('english_dev_new')}
        for name in ('v4_replay_clean','rl_prompt_pool_clean','acoustic_train'):
            self.assertFalse(invalid&{x['wav_path'] for x in read(name)})
        self.assertEqual(len({x['hashes'][1] for x in read('english_dev_new')}),40)
if __name__=='__main__':unittest.main()
