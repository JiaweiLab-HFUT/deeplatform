from core.hook.hook import Hook
from core.register.registryhub import R


@R.hook.register
class print_batch_log(Hook):
    event = 'after_iter'
    def __init__(self, interval = 200, priority = 100, event = 'after_iter'):
        super().__init__(priority)
        self.event = event
        self.interval = interval
        
    def run(self,  context, i, loss):
        if i%self.interval == 0:
            print(f'iter {i}: loss: {loss}')
