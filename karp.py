# autodiff features on the value


class value:
  def __init__(self, data, _children=(), _op='', label=''):
    self.data = data
    self._prev = set(_children)
    self._op = _op
    self.label = label

  def __repr__(self):
    return f"value(data={self.data})"

  def __add__(self, other):
    out = value(self.data + other.data, (self, other), '+')
    return out

  def __mul__(self, other):
    out = value(self.data * other.data, (self, other), '*')
    return out

  def differentiate(self):
    return

# you wrap the values around classe to do something with them, thus use dunder to operate on them i suppose

a = value(1)
b = value(2)

# now this prev based format, can lead us to different values, we can apply chain rule or differentiate on?
print((a + b)._prev)
