

output_file


# In[14]:


f_out = open(output_file, 'wb') 
pickle.dump((dv, model), f_out)
f_out.close()

