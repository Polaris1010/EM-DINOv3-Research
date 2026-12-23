y=np.concatenate(acc.pop('y'))
with (out/(name+'_'+k+'_dense.csv')).open('x') as f:
 writer=csv.writer(f);writer.writerow(['model','volume','layer','n','contact','roc','ap'])
 for l in list(acc):
  pred=np.concatenate(acc.pop(l))
  writer.writerow([name,k,l,len(y),int(y.sum()),*metric(y,pred)])
  f.flush()

