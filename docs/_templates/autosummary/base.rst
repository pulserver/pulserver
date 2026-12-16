{{ objname | escape | underline }}

.. currentmodule:: {{ module }}

.. auto{{ objtype }}:: {{ objname }}

{% if fullname not in everywhere %}
.. minigallery:: {{ fullname }}
   :add-heading: Gallery examples using ``{{ objname }}``
   :heading-level: ^
{% endif %}
