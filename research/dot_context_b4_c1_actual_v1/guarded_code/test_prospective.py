import unittest
import combine_b4 as C
class Tests(unittest.TestCase):
    def test_all_method_identity(self):
        rows=[dict(method=m,scene='s',input_sha='x',q_sha='q') for m in ('parent','oracle_X')]
        self.assertEqual(len(C.join(rows,('parent','oracle_X'),('scene','input_sha','q_sha'),1)),1)
        rows[1]['input_sha']='changed'
        with self.assertRaises(ValueError):C.join(rows,('parent','oracle_X'),('scene','input_sha','q_sha'),1)
    def test_missing_method(self):
        with self.assertRaises(ValueError):C.join([dict(method='parent',scene='s')],('parent','oracle_X'),('scene',),1)
if __name__=='__main__':unittest.main(verbosity=2)
