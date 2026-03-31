class Tensor:
    def __init__(self , data , _children = () , _op = '' , label = ''):
         self.data = data
         self.grad = 0.0
         self.prev = set(_children)
         self._op = _op 
         self.label = label 
         self._backward = lambda: None 
        
    def __repr__(self):
        return f"Tensor(data = {self.data} , op = {self._op} , label = {self.label})"
    def __add__(self , other) : 
        out = Tensor(self.data + other.data , (self , other) , '+')
        def _backward():
            self.grad += 1.0 * out.grad 
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out 
    def __mul__(self , other) :
        out = Tensor(self.data * other.data , (self , other) , '*')
        def _backward():
            self.grad += other.data * out.grad 
            other.grad += self.data * out.grad
        out._backward = _backward
        return out 
    def backward(self):
        topo = []
        visited = set() 

        def build_top(v):
            if v not in visited :
                visited.add(v)
                for child in v.prev:
                    build_top(child) 
                topo.append(v) 
        build_top(self) 
        self.grad = 1.0 
        for node in reversed(topo):
            node._backward() 
        

#extra help , personal guidance ::-  
        
""" f A.grad = 0.5, it means: "If you increase A by a little bit, the mistake will increase by 0.5."
If A.grad = -0.2, it means: "If you increase A, the mistake will decrease by 0.2."
Our goal in AI is to make the mistake zero."""



""" x = Tensor(0.0, label='x')
w = Tensor(0.0, label='w')
b = Tensor(0.0, label='b')
# This is like a single neuron! y = x*w + b
y = (x * w) + b
y.label = 'y'
print(y)
print(y.prev) """ 